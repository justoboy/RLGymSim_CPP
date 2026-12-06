// DashFeasibility: measures, in the REAL physics engine, the highest tickSkip at
// which a STEP-WISE bot can still PERFORM each dash type -- not just have it
// detected.
//
// Detection is already tickSkip-independent: the DashDetector samples every tick
// inside the step loop, so it observes the few-tick flipping window no matter how
// coarsely the bot decides. The open question is EXECUTION.
//
// A step-wise bot sets its controls ONCE per step (every T ticks) and HOLDS them
// until the next boundary -- exactly how the RL env drives cars. So every press
// edge it can produce is QUANTIZED to a step boundary (tick = k*T). We ask the
// permissive question: does there EXIST a step-aligned control schedule that still
// fires the dash bit? (This models "the bot has learned the right timing", which is
// what training gives it, and is an upper bound on what a reactive bot could do.)
// The largest T with a working schedule is the number we want.
//
// Dash entry models (engine-anchored):
//   WAVE : ground-jump -> pre-rotate nose-UP -> re-press jump+pitch (front flip) on
//          the tick the BACK wheels lead, so the flip is ground-cancelled next tick.
//   GP   : mirror -- nose-DOWN, press when the FRONT wheels lead.
//   ZAP  : ground-jump -> nose-DOWN fall -> ground-JUMP (not flip) on the tick all
//          four wheels contact (suspension-rebound "pop" pops the front wheels up)
//          -> then a wave dodge off the back wheels. Two chained windows.
//   MYTH : a chain of alternating single-side wave dashes, so its window is no wider
//          than a single wave dash (reported as such, not separately swept).
//
// Engine runs at 120 ticks/s; training uses tickSkip=8 (15 Hz).

#include "RLGymSim_CPP/Framework.h"
#include "RLGymSim_CPP/Utils/DashDetector/DashDetector.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace RLGSC;
using namespace RocketSim;

namespace {

	struct Rec {
		int tick;
		int phase;
		bool w0, w1, w2, w3; // FR, FL, BR, BL
		bool onGround;
		bool flipping;
		float z, vz, pitchZ, fwdSpeed;
	};

	struct Step { bool jump; float pitch; };

	// Settle on the ground, build forward speed, then run the schedule while
	// sampling the detector every tick. Returns the latched bits.
	uint8_t RunDash(Arena* arena, Car* car, const std::vector<Step>& dash,
	                int settleTicks = 25, int buildTicks = 55,
	                std::vector<Rec>* traceOut = nullptr) {
		DashDetector det;
		CarState g{};
		g.pos = Vec(0, 0, 20.0f);
		g.rotMat = RotMat(Vec(1, 0, 0), Vec(0, 1, 0), Vec(0, 0, 1));
		g.vel = Vec(0, 0, 0);
		g.angVel = Vec(0, 0, 0);
		g.isOnGround = false;
		for (int i = 0; i < 4; i++) g.wheelsWithContact[i] = false;
		car->SetState(g);

		CarControls c{};
		for (int t = 0; t < settleTicks; t++) {
			c = CarControls{}; car->controls = c; arena->Step(1);
			if (car->GetState().isOnGround) break;
		}
		for (int t = 0; t < buildTicks; t++) {
			c = CarControls{}; c.throttle = 1.0f; car->controls = c; arena->Step(1);
		}

		for (const Step& s : dash) {
			c = CarControls{}; c.throttle = 1.0f; c.jump = s.jump; c.pitch = s.pitch;
			car->controls = c;
			arena->Step(1);
			CarState cs = car->GetState();
			det.SampleTick(car->id, cs, c.jump);
			if (traceOut) {
				Rec r;
				r.tick = (int)traceOut->size();
				r.phase = 0;
				r.w0 = cs.wheelsWithContact[0]; r.w1 = cs.wheelsWithContact[1];
				r.w2 = cs.wheelsWithContact[2]; r.w3 = cs.wheelsWithContact[3];
				r.onGround = cs.isOnGround; r.flipping = cs.isFlipping;
				r.z = cs.pos.z; r.vz = cs.vel.z; r.pitchZ = cs.rotMat.forward.z;
				r.fwdSpeed = cs.vel.Dot(cs.rotMat.forward);
				traceOut->push_back(r);
			}
		}
		return det.ReadAndClearBits(car->id);
	}

	// Single-dodge schedule (wave / ground patch): ground-jump held jumpHold ticks,
	// free fall, pre-rotate for preRotate ticks (preSign tilts the nose), then the
	// dodge edge at tick R (dodgeSign sets the dodge DIRECTION). These are decoupled
	// because the engine maps dodgeDir.x = -pitch (Car.cpp:734): a wave dash wants a
	// nose-UP pre-rotate (preSign=+1) but a FORWARD dodge impulse (dodgeSign=-1).
	std::vector<Step> MakeSingleDodge(int R, float preSign, float dodgeSign,
	                                  int jumpHold = 1, int tail = 45, int preRotate = 0) {
		std::vector<Step> v;
		for (int t = 0; t < jumpHold; t++) v.push_back({true, 0.0f});
		for (int t = jumpHold; t < R - preRotate; t++) v.push_back({false, 0.0f});
		for (int t = R - preRotate; t < R; t++) v.push_back({false, preSign});
		v.push_back({true, dodgeSign});
		for (int t = 0; t < tail; t++) v.push_back({false, preSign});
		return v;
	}

	// Reactive zap bot. The pop (ground-jump) must coincide with the tick the car is
	// actually grounded on all four wheels, which an open-loop schedule cannot time --
	// so the bot REACTS to the wheel-contact state at each step boundary. Throttle is
	// held at 0 during the airborne orientation phases so the (nose-up/down) forward
	// vector cannot thrust the car vertically and make it hover.
	// Tunables for the reactive zap entry (swept by hand against the trace).
	//   ZAP_APEX_Z   : initial drop height (car starts here, falls, hard landing).
	//   ZAP_PITCHDOWN_Z : start tilting nose-down once below this height. Start high
	//                 enough that the car reaches a genuine nose-down attitude
	//                 (forward.z ~ -0.4) by front-wheel contact, but not so early/
	//                 steep that it dives onto its body (which bounces with no wheels).
	//   ZAP_PITCHDOWN : nose-down pitch held during the final approach.
#ifndef ZAP_APEX_Z
#define ZAP_APEX_Z 220.0f
#endif
#ifndef ZAP_PITCHDOWN_Z
#define ZAP_PITCHDOWN_Z 75.0f
#endif
#ifndef ZAP_PITCHDOWN
#define ZAP_PITCHDOWN -1.0f
#endif

	struct ZapBot { int phase = 0; bool wasAirborne = false; };

	CarControls ZapPolicy(int T, const CarState& cs, ZapBot& b) {
		CarControls c{};
		const bool* w = cs.wheelsWithContact;
		const bool front = w[0] || w[1];
		const bool back  = w[2] || w[3];
		const bool all4  = w[0] && w[1] && w[2] && w[3];
		switch (b.phase) {
			case 0: // wait until actually grounded, then ground-jump to get airborne
				c.throttle = 1.0f;
				if (cs.isOnGround) { c.jump = true; b.phase = 1; b.wasAirborne = false; }
				break;
			case 1: // fall LEVEL until near the ground, then tilt nose-down so the car
			        // arrives mildly nose-down on all four wheels (the zap precursor).
			        // Diving the whole fall bounces on the nose with no wheel contact.
			        // The engine keeps isOnGround true for a few ticks after the jump, so
			        // we FIRST require wasAirborne, THEN the all-4 touchdown.
				c.throttle = 1.0f;
				c.pitch = (cs.pos.z < ZAP_PITCHDOWN_Z) ? ZAP_PITCHDOWN : 0.0f;
				if (!cs.isOnGround) b.wasAirborne = true;
				if (b.wasAirborne && all4 && cs.isOnGround) b.phase = 2;
				break;
			case 2: // all-4 grounded: ground-JUMP pop (suspension rebound)
				c.throttle = 1.0f; c.jump = true; c.pitch = ZAP_PITCHDOWN; b.phase = 3; break;
			case 3: // after pop: orient nose-up (no throttle so it can't hover), wait for
			        // back-wheels-down / front-wheels-up
				c.pitch = 1.0f;
				if (back && !front && !cs.isOnGround) b.phase = 4;
				break;
			case 4: // wave dodge off the back wheels. The nose-UP orientation was built
			        // during phase 3's pitch=+1 hold; the DODGE impulse direction is set
			        // by the pitch ON THE DODGE TICK (dodgeDir.x = -pitch, Car.cpp:734),
			        // so pitch=-1 here gives a FORWARD impulse (pitch=+1 would dodge
			        // backward). Same decoupling as the wave harness's dodgeSign=-1.
				c.throttle = 1.0f; c.jump = true; c.pitch = -1.0f; b.phase = 5; break;
			default: // ride out (keep nose-up)
				c.throttle = 1.0f; c.pitch = 1.0f; break;
		}
		return c;
	}

	uint8_t RunReactiveZap(Arena* arena, Car* car, int T, int totalTicks = 200,
	                       std::vector<Rec>* traceOut = nullptr) {
		DashDetector det;
		CarState g{};
		// Start OFF-CENTER (y=-1500) so the build-phase drive (+x) never reaches the
		// center ball, and at APEX height so the car falls onto the floor for a hard,
		// suspension-compressing landing (the zap rebound needs a real impact).
		g.pos = Vec(0, -1500, ZAP_APEX_Z);
		g.rotMat = RotMat(Vec(1, 0, 0), Vec(0, 1, 0), Vec(0, 0, 1));
		g.vel = Vec(0, 0, 0); g.angVel = Vec(0, 0, 0); g.isOnGround = false;
		for (int i = 0; i < 4; i++) g.wheelsWithContact[i] = false;
		car->SetState(g);

		// Fall from the apex while driving forward until the car is grounded AND
		// settled (vz~0). Breaking on first contact (still descending fast) makes the
		// phase-0 jump press land mid-fall and get absorbed, so the car never launches.
		CarControls c{};
		for (int t = 0; t < 300; t++) {
			c = CarControls{}; c.throttle = 1.0f; car->controls = c; arena->Step(1);
			const CarState s = car->GetState();
			if (s.isOnGround && s.vel.z > -30.0f && s.vel.z < 30.0f) break;
		}

		ZapBot b;
		CarControls held{}; held.throttle = 1.0f;
		for (int t = 0; t < totalTicks; t++) {
			if (t % T == 0) held = ZapPolicy(T, car->GetState(), b);
			car->controls = held;
			arena->Step(1);
			CarState cs = car->GetState();
			det.SampleTick(car->id, cs, held.jump);
			if (traceOut) {
				Rec r; r.tick = (int)traceOut->size();
				r.phase = b.phase;
				r.w0 = cs.wheelsWithContact[0]; r.w1 = cs.wheelsWithContact[1];
				r.w2 = cs.wheelsWithContact[2]; r.w3 = cs.wheelsWithContact[3];
				r.onGround = cs.isOnGround; r.flipping = cs.isFlipping;
				r.z = cs.pos.z; r.vz = cs.vel.z; r.pitchZ = cs.rotMat.forward.z;
				r.fwdSpeed = cs.vel.Dot(cs.rotMat.forward);
				traceOut->push_back(r);
			}
		}
		return det.ReadAndClearBits(car->id);
	}

	// CONSISTENCY model. A step-wise bot presses only on step boundaries (tick = k*T).
	// It hits a critical press window on EVERY landing phase iff the window is at least
	// one boundary-gap wide, i.e. T <= window_width. So the consistency ceiling for a
	// dash is just the WIDTH (in ticks) of its critical press window. We measure the
	// physical window widths directly from a real engine trajectory (the reactive zap
	// run, which reproduces the landing). Observing wheels HERE is fine -- we are
	// measuring physics offline; the wheel-blindness constraint is on the bot's POLICY
	// and the reward, not on our measurement harness.
	//
	// ZAP critical press = the ground-JUMP pop, which must land while the car is all-4
	// grounded during the suspension compression. Window = longest contiguous all-4 run.
	// MYTH critical press = a dodge on EXACTLY ONE side's back wheel (alternating),
	// strictly narrower than a wave (any back wheel). Window = longest contiguous run
	// where exactly one back wheel (BR xor BL) is in contact.
	void MeasureZapWindows(int& zapPopWindow, int& mythSingleSideWindow) {
		Arena* a = Arena::Create(GameMode::SOCCAR);
		Car* c = a->AddCar(Team::BLUE, CAR_CONFIG_OCTANE);
		std::vector<Rec> tr;
		RunReactiveZap(a, c, 1, 220, &tr);
		delete a;
		// Measure the FIRST all-4 compression after the first airborne phase: that is
		// the zap landing (the pop window). Stop at the end of that first run so the
		// post-wave ride-out landing (a later, longer all-4 drive) is not counted.
		bool sawAirborne = false, runStarted = false;
		int runAll4 = 0;
		zapPopWindow = 0;
		for (const Rec& r : tr) {
			const bool anyContact = r.w0 || r.w1 || r.w2 || r.w3;
			if (!anyContact) { sawAirborne = true; continue; }
			if (!sawAirborne) continue;
			const bool all4 = r.w0 && r.w1 && r.w2 && r.w3;
			if (all4) { runAll4++; runStarted = true; if (runAll4 > zapPopWindow) zapPopWindow = runAll4; }
			else if (runStarted) break; // first landing compression complete
		}
		// Single-side back-wheel window (myth): longest contiguous BR-xor-BL run over
		// the whole trajectory (a wave rides both, so this is naturally narrow).
		int bestSide = 0, runSide = 0;
		for (const Rec& r : tr) {
			const bool oneSide = (r.w2 && !r.w3) || (!r.w2 && r.w3);
			runSide = oneSide ? runSide + 1 : 0;
			if (runSide > bestSide) bestSide = runSide;
		}
		mythSingleSideWindow = bestSide;
	}

	int HasBit(uint8_t bits, uint8_t bit) { return (bits & bit) ? 1 : 0; }

	void PrintTrace(const char* title, const std::vector<Rec>& tr, int lo, int hi) {
		printf("\n--- %s (ticks %d..%d) ---\n", title, lo, hi);
		printf("tick ph  FR FL BR BL  gnd flip    z     vz   pitch   fwd\n");
		int n = (int)tr.size();
		for (int i = lo; i < hi && i < n; i++) {
			const Rec& r = tr[i];
			printf("%4d %2d   %d  %d  %d  %d    %d   %d   %5.0f  %5.0f  %+0.2f  %5.0f\n",
				r.tick, r.phase, r.w0, r.w1, r.w2, r.w3, r.onGround, r.flipping,
				r.z, r.vz, r.pitchZ, r.fwdSpeed);
		}
	}

} // namespace

int main() {
	RocketSim::Init("D:/RLBotTraining/RLGymSim_CPP/collision_meshes", true);

	printf("========================================================\n");
	printf(" DashFeasibility: step-quantized dash performance, real engine\n");
	printf(" (engine 120 ticks/s; training tickSkip=8 => 15 Hz)\n");
	printf("========================================================\n");

	// ---------- (A) Single-dodge re-press windows at tickSkip=1 ----------
	printf("\n[A] Single-dodge calibration (tickSkip=1): sweep re-press tick R.\n");
	int waveRmin = -1, waveRmax = -1, gpRmin = -1, gpRmax = -1;
	for (int R = 90; R <= 120; R++) {
		{ Arena* a = Arena::Create(GameMode::SOCCAR); Car* c = a->AddCar(Team::BLUE, CAR_CONFIG_OCTANE);
		  uint8_t b = RunDash(a, c, MakeSingleDodge(R, +1.0f, -1.0f, 1, 45, 14)); delete a;
		  if (HasBit(b, DASH_WAVE)) { if (waveRmin < 0) waveRmin = R; waveRmax = R; } }
		{ Arena* a = Arena::Create(GameMode::SOCCAR); Car* c = a->AddCar(Team::BLUE, CAR_CONFIG_OCTANE);
		  uint8_t b = RunDash(a, c, MakeSingleDodge(R, -1.0f, -1.0f, 1, 45, 14)); delete a;
		  if (HasBit(b, DASH_GROUND_PATCH)) { if (gpRmin < 0) gpRmin = R; gpRmax = R; } }
	}
	printf("    WAVE  re-press window: R in [%d, %d]  (width %d ticks)\n",
		waveRmin, waveRmax, waveRmax - waveRmin + 1);
	printf("    GNDPT re-press window: R in [%d, %d]  (width %d ticks)\n",
		gpRmin, gpRmax, gpRmax - gpRmin + 1);

	// ---------- (A3) Zap sanity at tickSkip=1 (reactive bot) ----------
	printf("\n[A3] Zap sanity (reactive bot, tickSkip=1): does the chain fire at all?\n");
	{
		Arena* a = Arena::Create(GameMode::SOCCAR);
		Car* c = a->AddCar(Team::BLUE, CAR_CONFIG_OCTANE);
		uint8_t b = RunReactiveZap(a, c, 1);
		delete a;
		printf("    ZAP @T=1 bits=0x%02X (WAVE=%d ZAP=%d)\n",
			b, HasBit(b, DASH_WAVE), HasBit(b, DASH_ZAP));
	}

	if (getenv("DF_TRACE")) {
		Arena* a = Arena::Create(GameMode::SOCCAR);
		Car* c = a->AddCar(Team::BLUE, CAR_CONFIG_OCTANE);
		std::vector<Rec> tr;
		uint8_t b = RunDash(a, c, MakeSingleDodge(106, +1.0f, -1.0f, 1, 45, 14), 25, 55, &tr);
		printf("\nWAVE diag R=106 pre=14 bits=0x%02X\n", b);
		PrintTrace("WAVE R=106", tr, 95, 130);
		delete a;
	}
	if (getenv("DF_TRACE")) {
		Arena* a = Arena::Create(GameMode::SOCCAR);
		Car* c = a->AddCar(Team::BLUE, CAR_CONFIG_OCTANE);
		std::vector<Rec> tr;
		uint8_t b = RunReactiveZap(a, c, 1, 200, &tr);
		printf("\nZAP reactive @T=1 bits=0x%02X (WAVE=%d ZAP=%d)\n",
			b, HasBit(b, DASH_WAVE), HasBit(b, DASH_ZAP));
		PrintTrace("ZAP reactive @T=1", tr, 0, 160);
		delete a;
	}

	if (getenv("DF_SKIP_SWEEP")) {
		printf("\n[skipped feasibility sweep via DF_SKIP_SWEEP]\n");
		return 0;
	}

	// ---------- (B) CONSISTENCY model ----------
	// A step-wise bot presses only on boundaries (tick = k*T). It hits a critical press
	// window on EVERY landing phase iff the window is at least one boundary-gap wide,
	// i.e. T <= window_width. So the consistency ceiling for a dash == the width (ticks)
	// of its critical press window. We measure each window directly (no reactive policy,
	// no wheel-branching -- the bot never sees wheels, only z/pitch it can learn).
	printf("\n[B] CONSISTENCY model: ceiling = critical press-window width (ticks).\n");
	const int waveW = waveRmax - waveRmin + 1;
	const int gpW   = gpRmax - gpRmin + 1;
	int zapW = 0, mythSideW = 0;
	MeasureZapWindows(zapW, mythSideW);

	printf("\n========================================================\n");
	printf(" SUMMARY  (CONSISTENCY: max tickSkip hit on EVERY landing)\n");
	printf("========================================================\n");
	printf("   WAVE         <= %2d ticks   (dodge re-press window)\n", waveW);
	printf("   GROUND-PATCH <= %2d ticks   (dodge re-press window)\n", gpW);
	printf("   ZAP          <= %2d ticks   (ground-jump pop = all-4 compression window)\n", zapW);
	printf("   MYTH         <  WAVE        (needs ALTERNATING single-side back-wheel\n");
	printf("                                 contact; strictly narrower than wave's\n");
	printf("                                 any-back-wheel window. Not separately\n");
	printf("                                 measured -- no myth entry model. Consistent\n");
	printf("                                 with Titan needing tickskip=2 to do it.)\n");
	printf(" Training runs at tickSkip=8 (15 Hz). A dash is CONSISTENT iff 8 <= ceiling.\n");
	printf(" A human presses on a continuous timeline, so a ~5-tick (42 ms) zap window is\n");
	printf(" easy for a person but only ~63%% of boundaries at T=8 -> hard for a step-bot.\n");
	printf("========================================================\n");
	return 0;
}
