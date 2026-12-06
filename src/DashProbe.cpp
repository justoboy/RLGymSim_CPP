// DashProbe: unit harness for the tick-accurate DashDetector.
//
// It feeds synthetic per-tick CarState sequences (no physics engine) directly into
// DashDetector::SampleTick and asserts the latched DashBits that ReadAndClearBits
// returns per "step". This validates the wave / ground-patch / zap / myth / wall
// detectors and the aerial-flip negative case before the terms are relied on in training.
//
// Wheel layout (CarState::wheelsWithContact[4]): [0] FR, [1] FL, [2] BR, [3] BL.
// isOnGround is modelled as (>=3 wheels) by the caller, matching the engine.

#include "RLGymSim_CPP/Utils/DashDetector/DashDetector.h"
#include <cstdio>
#include <vector>

using namespace RLGSC;
using RocketSim::CarState;
using RocketSim::Vec;
using RocketSim::RotMat;

namespace {

	int g_failures = 0;

	void Check(bool cond, const char* label) {
		if (cond) {
			printf("  [PASS] %s\n", label);
		} else {
			printf("  [FAIL] %s\n", label);
			g_failures += 1;
		}
	}

	// Build one tick's CarState. forwardSpeed is vel.x (forward = +X when pitchZ == 0).
	// pitchZ tilts the nose (forward.z); we keep forward.x == 1 so vel.Dot(forward) == velX.
	struct Tick {
		bool onGround = false;
		bool wheels[4] = { false, false, false, false };
		bool isFlipping = false;
		float velX = 0;
		float pitchZ = 0;
		float z = 90;
		bool wall = false;
		bool jump = false;
	};

	CarState MakeState(const Tick& t) {
		CarState cs;
		cs.isOnGround = t.onGround;
		for (int i = 0; i < 4; i++)
			cs.wheelsWithContact[i] = t.wheels[i];
		cs.isFlipping = t.isFlipping;
		cs.vel = Vec(t.velX, 0, 0);
		cs.rotMat = RotMat(Vec(1, 0, t.pitchZ), Vec(0, 1, 0), Vec(0, 0, 1));
		cs.pos = Vec(0, 0, t.z);
		cs.isBoosting = false;
		cs.worldContact.hasContact = t.wall;
		cs.worldContact.contactNormal = t.wall ? Vec(1, 0, 0) : Vec(0, 0, 1);
		return cs;
	}

	// Feed a tick sequence as a single "step" and return the latched bits.
	uint8_t RunStep(DashDetector& det, const std::vector<Tick>& seq) {
		for (const Tick& t : seq) {
			CarState cs = MakeState(t);
			det.SampleTick(0, cs, t.jump);
		}
		return det.ReadAndClearBits(0);
	}

	// ---- Reusable tick builders ----

	// A grounded "settle" tick (all four wheels, not flipping).
	Tick Grounded(float velX) {
		Tick t;
		t.onGround = true;
		t.wheels[0] = t.wheels[1] = t.wheels[2] = t.wheels[3] = true;
		t.velX = velX;
		return t;
	}

	// An airborne tick (no wheels).
	Tick Airborne(float velX, float pitchZ, float z, bool flipping) {
		Tick t;
		t.onGround = false;
		t.velX = velX;
		t.pitchZ = pitchZ;
		t.z = z;
		t.isFlipping = flipping;
		return t;
	}

	// A touchdown tick: given wheels, isOnGround derived from >=3 wheels.
	Tick Touch(const bool wheels[4], float velX, float pitchZ, bool flipping) {
		Tick t;
		int n = (int)wheels[0] + (int)wheels[1] + (int)wheels[2] + (int)wheels[3];
		t.onGround = n >= 3;
		for (int i = 0; i < 4; i++)
			t.wheels[i] = wheels[i];
		t.velX = velX;
		t.pitchZ = pitchZ;
		t.isFlipping = flipping;
		return t;
	}

	// A forward wave dash: airborne dodge (nose up) -> back-wheel touch -> settle.
	// For a wall dash, the dodge fires while the car is in contact with the wall, so the
	// wall flag is set on the ARM tick (the first airborne flipping tick).
	std::vector<Tick> WaveDash(float velX, bool wall = false) {
		const float P = 0.6f; // nose up
		std::vector<Tick> s;
		s.push_back(Grounded(velX));
		Tick arm = Airborne(velX, P, 120, true); arm.wall = wall; // dodge fires
		s.push_back(arm);
		s.push_back(Airborne(velX, P, 120, true));
		bool backOnly[4] = { false, false, true, true };
		s.push_back(Touch(backOnly, velX + 40, P, true)); // first contact: back wheels
		s.push_back(Grounded(velX + 40));                  // settle -> cancel
		return s;
	}

	// A ground patch: airborne dodge (nose down) -> front-wheel touch -> settle.
	std::vector<Tick> GroundPatch(float velX) {
		const float P = -0.6f; // nose down
		std::vector<Tick> s;
		s.push_back(Grounded(velX));
		s.push_back(Airborne(velX, P, 110, true));
		bool frontOnly[4] = { true, true, false, false };
		s.push_back(Touch(frontOnly, velX, P, true));  // first contact: front wheels
		s.push_back(Grounded(velX));                   // settle -> cancel
		return s;
	}

	// A zap dash: a nose-DOWN all-4-wheel landing that is immediately ground-JUMPED
	// (suspension rebound pops the front wheels up, back wheels stay down), which then
	// chains straight into a forward wave dash. The ground-jump is NOT a flip.
	std::vector<Tick> ZapDash(float velX) {
		std::vector<Tick> s;
		s.push_back(Grounded(velX));                       // approach, flat
		s.push_back(Airborne(velX, -0.6f, 110, false));    // falling, nose down, no flip
		bool all4[4] = { true, true, true, true };
		s.push_back(Touch(all4, velX, -0.6f, false));      // all-4 nose-down touchdown
		Tick pop = Grounded(velX); pop.jump = true;        // ground-JUMP edge (the pop)
		s.push_back(pop);
		const float P = 0.6f;                              // chain into a wave dash
		s.push_back(Airborne(velX, P, 120, true));         // dodge fires (nose up)
		s.push_back(Airborne(velX, P, 120, true));
		bool backOnly[4] = { false, false, true, true };
		s.push_back(Touch(backOnly, velX + 40, P, true));  // back-wheel touchdown
		s.push_back(Grounded(velX + 40));                  // settle -> cancel
		return s;
	}

} // namespace

int main() {
	printf("DashProbe: validating DashDetector\n");

	// ---- Forward wave dash ----
	{
		DashDetector det;
		uint8_t bits = RunStep(det, WaveDash(600));
		printf("wave dash bits = 0x%02X\n", bits);
		Check((bits & DASH_WAVE) != 0, "wave dash sets DASH_WAVE");
		Check((bits & DASH_GROUND_PATCH) == 0, "wave dash not ground patch");
		Check((bits & DASH_MYTH) == 0, "single wave not myth");
		Check((bits & DASH_WALL) == 0, "flat wave not wall");
	}

	// ---- Ground patch ----
	{
		DashDetector det;
		uint8_t bits = RunStep(det, GroundPatch(400));
		printf("ground patch bits = 0x%02X\n", bits);
		Check((bits & DASH_GROUND_PATCH) != 0, "ground patch sets DASH_GROUND_PATCH");
		Check((bits & DASH_WAVE) == 0, "ground patch not wave");
	}

	// ---- Wall dash ----
	{
		DashDetector det;
		uint8_t bits = RunStep(det, WaveDash(600, /*wall=*/true));
		printf("wall dash bits = 0x%02X\n", bits);
		Check((bits & DASH_WALL) != 0, "wall dash sets DASH_WALL");
		Check((bits & DASH_WAVE) == 0, "wall dash not plain wave");
	}

	// ---- Zap dash: nose-down all-4 landing -> ground-jump pop -> wave dash ----
	{
		DashDetector det;
		uint8_t bits = RunStep(det, ZapDash(500));
		printf("zap dash bits = 0x%02X\n", bits);
		Check((bits & DASH_WAVE) != 0, "zap includes DASH_WAVE");
		Check((bits & DASH_ZAP) != 0, "zap sets DASH_ZAP");
	}

	// ---- Negative: a lone wave dash (no preceding zap pop) is NOT a zap ----
	{
		DashDetector det;
		uint8_t bits = RunStep(det, WaveDash(600));
		printf("lone wave (no zap) bits = 0x%02X\n", bits);
		Check((bits & DASH_WAVE) != 0, "lone wave sets DASH_WAVE");
		Check((bits & DASH_ZAP) == 0, "lone wave does NOT set DASH_ZAP");
	}

	// ---- Negative: a ground patch chained into a wave dash is NOT a zap ----
	// (The old model keyed zap off a ground patch; the corrected model requires the
	//  nose-down all-4-wheel landing + ground-jump pop, which a ground patch lacks.)
	{
		DashDetector det;
		RunStep(det, GroundPatch(500));
		uint8_t bits = RunStep(det, WaveDash(560));
		printf("ground-patch->wave bits = 0x%02X\n", bits);
		Check((bits & DASH_WAVE) != 0, "ground-patch->wave still sets DASH_WAVE");
		Check((bits & DASH_ZAP) == 0, "ground-patch->wave does NOT set DASH_ZAP");
	}

	// ---- Myth dash: 3 alternating single-side back-wheel dashes ----
	{
		DashDetector det;
		const float P = 0.6f;
		uint8_t last = 0;
		const bool leftOnly[4] = { false, false, false, true };
		const bool rightOnly[4] = { false, false, true, false };
		for (int i = 0; i < 3; i++) {
			const bool* side = (i % 2 == 0) ? leftOnly : rightOnly;
			std::vector<Tick> s;
			s.push_back(Grounded(600));
			s.push_back(Airborne(600, P, 120, true));
			s.push_back(Touch(side, 640, P, true)); // single-side back wheel
			s.push_back(Grounded(640));
			last = RunStep(det, s);
		}
		printf("myth dash bits = 0x%02X\n", last);
		Check((last & DASH_WAVE) != 0, "myth includes DASH_WAVE");
		Check((last & DASH_MYTH) != 0, "alternating run sets DASH_MYTH");
	}

	// ---- Negative: aerial flip (real takeoff) must not register a dash ----
	{
		DashDetector det;
		std::vector<Tick> s;
		s.push_back(Grounded(300));
		s.push_back(Airborne(300, 0.8f, 120, true));
		s.push_back(Airborne(300, 0.8f, 260, true)); // climbing fast
		s.push_back(Airborne(300, 0.8f, 420, true));
		s.push_back(Airborne(300, 0.8f, 600, false));
		uint8_t bits = RunStep(det, s);
		printf("aerial flip bits = 0x%02X\n", bits);
		Check(bits == DASH_NONE, "aerial flip registers no dash bits");
	}

	// ---- Negative: slow dodge (no burst) must not register a dash ----
	{
		DashDetector det;
		uint8_t bits = RunStep(det, WaveDash(100)); // below MIN_DASH_SPEED
		printf("slow dodge bits = 0x%02X\n", bits);
		Check(bits == DASH_NONE, "slow dodge registers no dash bits");
	}

	printf("\nDashProbe: %s (%d failure%s)\n",
		g_failures == 0 ? "ALL PASS" : "FAILURES",
		g_failures, g_failures == 1 ? "" : "s");
	return g_failures == 0 ? 0 : 1;
}
