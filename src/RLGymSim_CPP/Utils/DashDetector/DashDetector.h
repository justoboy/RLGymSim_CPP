#pragma once
#include "../../Framework.h"
#include <unordered_map>

// DashDetector: tick-accurate detection of the ground-dodge "dash" family
// (wave dash, zap dash, myth dash, ground patch, wall dash).
//
// Why tick-accurate: a dash is a dodge that is initiated while the car is briefly
// airborne (fewer than 3 wheels touching) and is then CANCELLED against the ground
// within a few ticks. The engine force-clears the flip flags the instant 3+ wheels
// touch, and rewards are only sampled once per step (every ~8 ticks), so a reward
// term can never observe the grounded-dodge window on its own. This detector is fed
// one sample per simulated tick from the step loop and latches per-car event bits that
// the reward terms read at step resolution.
//
// Wheel layout (RocketSim CarState::wheelsWithContact[4]):
//   [0] front-right, [1] front-left, [2] back-right, [3] back-left.
//   isOnGround == (number of wheels in contact >= 3).
//
// The family is distinguished by WHICH wheels are in contact at the moment the dodge
// fires (the car's pitch) and by the resulting forward-speed burst:
//   - forward wave dash : nose UP  (back wheels down, front wheels off), big forward burst
//   - ground patch      : nose DOWN (front wheels down, back wheels off), little/no burst
//   - zap dash          : a nose-DOWN all-4-wheel landing that is immediately ground-JUMPED
//                         (suspension rebound cancels most of the jump force, popping the
//                         front wheels up while the back wheels stay down), which then chains
//                         straight into a forward wave dash
//   - myth dash         : alternating single-side back-wheel dashes (left, then right, ...)
//   - wall dash         : a wave dash initiated against a wall (world contact, ~horizontal normal)
//
// These are heuristic v1 detectors with conservative thresholds; the exact constants are
// tunable and are exercised by the DashProbe harness before being relied on in training.

namespace RLGSC {

	// Per-step latched event bits, stored on PlayerData::dashBits and read by the dash
	// reward terms. A bit is set if the event occurred at least once during the step.
	enum DashBits : uint8_t {
		DASH_NONE        = 0,
		DASH_WAVE        = 1 << 0, // forward wave dash (nose-up back-wheel dodge cancel)
		DASH_GROUND_PATCH= 1 << 1, // nose-down front-wheel dodge cancel (no burst)
		DASH_ZAP         = 1 << 2, // nose-down landing -> micro-jump pop -> forward wave dash
		DASH_MYTH        = 1 << 3, // alternating-side chain dash
		DASH_WALL        = 1 << 4  // wave dash initiated off a wall
	};

	class DashDetector {
	public:
		DashDetector() = default;

		// Call once per simulated tick, for every car, AFTER the engine has updated that
		// car's wheel-contact state for the tick (i.e. after Arena::Step(1)). Takes the
		// car's state snapshot and the current jump input directly (rather than a Car&)
		// so the detector is decoupled from the engine and unit-testable.
		void SampleTick(uint32_t carId, const CarState& cs, bool jumpInput);

		// Returns the event bits accumulated for a car since the last ReadAndClear
		// (i.e. over the current step), then clears them. Called once per step per player.
		uint8_t ReadAndClearBits(uint32_t carId);

		// Clears all per-car state (call on episode reset).
		void Reset();

	private:
		struct DashCarState {
			bool wasFlipping = false;     // isFlipping on the previous tick
			bool wasOnGround = true;      // isOnGround on the previous tick
			bool prevAllFour = true;      // all-4-wheel-contact on the previous tick

			// Candidate (armed) dodge, awaiting ground-cancel confirmation.
			bool   armed = false;
			int    armTick = -1;          // detector tick when the dodge fired
			bool   armPitchUp = false;    // nose pitched up at arm (forward.z > thresh)
			bool   armPitchDown = false;  // nose pitched down at arm (forward.z < -thresh)
			bool   armWall = false;       // world contact with ~horizontal normal at arm
			bool   armBoosting = false;   // boost was draining at arm (excludes boost-dash)
			float  armSpeed = 0;          // horizontal speed at arm
			float  armZ = 0;              // car z at arm
			float  maxZSinceArm = 0;      // highest z reached since arm (rejects real takeoffs)

			// Landing (ground-cancel) wheel config, captured on the first tick after arm
			// where any wheel makes contact. The dash sub-type is classified from THIS,
			// matching the wheel-based definitions (back-wheel landings = wave family,
			// front-wheel-only landings = ground patch / zap).
			bool   landed = false;
			bool   landFront = false;     // any front wheel in contact at landing
			bool   landBack = false;      // any back wheel in contact at landing
			bool   landLeftBack = false;  // back-left wheel in contact at landing
			bool   landRightBack = false; // back-right wheel in contact at landing
			float  landSpeed = 0;         // horizontal speed at landing (the dash burst)

			// Jump-input edge tracking (the engine copies controls->lastControls at tick
			// end, so the detector keeps its own previous jump input).
			bool   prevJump = false;

			// Zap-dash support. A zap is: a nose-DOWN all-4-wheel landing (front wheels
			// compress first, back wheels a tick or two later) IMMEDIATELY ground-JUMPED
			// (not flipped). The suspension rebound + downward momentum cancel most of the
			// jump force, so the front wheels pop up while the back wheels stay down --
			// exactly the nose-up/back-down posture a wave dash needs. The wave dash that
			// chains out of that pop is the zap. We track:
			//   lastNoseDownAll4Tick : tick of the most recent airborne->grounded
			//                          transition with all 4 wheels down + nose pitched down
			//   lastZapPopTick       : tick of a ground-jump edge that occurred within
			//                          ZAP_WINDOW_TICKS of such a landing (the "pop")
			// A wave dash whose arm tick falls within ZAP_WINDOW_TICKS of lastZapPopTick
			// is flagged as a zap.
			//
			// NOTE: the car does NOT stay nose-down through the whole all-4 touchdown.
			// It is nose-down while the FRONT wheels lead the compression, then rotates
			// level as the back wheels come down (the all-4 / isOnGround edge can be ~10
			// ticks after the last nose-down tick). So we track the most recent tick the
			// car was airborne-and-nose-down (lastNoseDownTick) and accept an all-4
			// landing as a zap precursor if it follows that within NOSEDOWN_WINDOW_TICKS.
			int    lastNoseDownTick     = -1000; // airborne & forward.z < -PITCH_DOWN_THRESH
			int    lastNoseDownAll4Tick = -1000;
			int    lastZapPopTick       = -1000;

			// Myth-dash support: alternation of single-side back-wheel dashes.
			int    lastDashTick = -1000;
			int    lastDashSide = 0;      // 0 none, 1 left-back, 2 right-back
			int    mythRun = 0;           // consecutive alternating dashes

			// Event bits accumulated since the last ReadAndClearBits (per-step latch).
			uint8_t pendingBits = DASH_NONE;
		};

		std::unordered_map<uint32_t, DashCarState> _states;
		uint64_t _tick = 0;
	};

} // namespace RLGSC
