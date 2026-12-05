#include "DashDetector.h"
#include <cmath>

namespace RLGSC {

	// ---- Tunable thresholds (v1 heuristics; exercised by the DashProbe harness) ----
	namespace {
		// A dash is a dodge that gets ground-cancelled quickly and stays low. If the car
		// climbs more than this since the dodge fired, it was a real aerial flip, not a dash.
		constexpr float  MAX_RISE_UU        = 160.0f;
		// Ticks to wait for the ground-cancel after the dodge fires before giving up.
		constexpr int    CANCEL_WINDOW_TICKS = 12;
		// A nose-down landing is considered "recent" for zap chaining within this many ticks.
		constexpr int    ZAP_WINDOW_TICKS    = 14;
		// Consecutive alternating single-side back-wheel dashes needed for a myth dash.
		constexpr int    MYTH_MIN_RUN        = 3;
		// Max gap between dashes in a myth chain.
		constexpr int    MYTH_LINK_TICKS     = 20;
		// worldContact normal z below this (i.e. ~horizontal normal) counts as wall contact.
		constexpr float  WALL_NORMAL_Z_MAX   = 0.4f;
		// Minimum forward speed for a dash to count (rejects stationary dodge spam).
		constexpr float  MIN_DASH_SPEED      = 200.0f;
		// Nose pitch (rotMat.forward.z) magnitude to call a dodge nose-up / nose-down.
		constexpr float  PITCH_UP_THRESH     = 0.3f;
		constexpr float  PITCH_DOWN_THRESH   = 0.3f;
	}

	void DashDetector::Reset() {
		_states.clear();
		_tick = 0;
	}

	uint8_t DashDetector::ReadAndClearBits(uint32_t carId) {
		auto it = _states.find(carId);
		if (it == _states.end())
			return DASH_NONE;
		uint8_t bits = it->second.pendingBits;
		it->second.pendingBits = DASH_NONE;
		return bits;
	}

	void DashDetector::SampleTick(uint32_t id, const CarState& cs, bool jumpInput) {
		DashCarState& st = _states[id];

		const bool* w = cs.wheelsWithContact;
		const bool frontContact = w[0] || w[1];
		const bool backContact  = w[2] || w[3];
		const bool leftBack     = w[3];
		const bool rightBack    = w[2];

		const float forwardSpeed = cs.vel.Dot(cs.rotMat.forward);
		const float pitchZ = cs.rotMat.forward.z; // >0 nose up, <0 nose down
		// The engine copies controls->lastControls at tick end, so cs.lastControls.jump
		// already equals this tick's input when we sample post-tick. Track our own edge.
		const bool  jumpPressEdge = jumpInput && !st.prevJump;

		// Track a nose-down (front-wheel-only) landing tick for zap chaining. A zap is a
		// wave dash that immediately follows such a landing popped with a micro-jump.
		if (!cs.isOnGround && frontContact && !backContact) {
			st.lastNoseDownTick = (int)_tick;
			if (jumpPressEdge)
				st.noseDownJumpPress = true;
		}

		// Rising edge of a dodge: arm a candidate dash. The car is airborne when a dodge
		// fires, so wheel contact is unreliable here; record pitch/wall/speed instead and
		// classify the sub-type from the LANDING wheel config captured below.
		if (cs.isFlipping && !st.wasFlipping) {
			st.armed = true;
			st.armTick = (int)_tick;
			st.armPitchUp = pitchZ > PITCH_UP_THRESH;
			st.armPitchDown = pitchZ < -PITCH_DOWN_THRESH;
			st.armWall = cs.worldContact.hasContact
				&& std::fabs(cs.worldContact.contactNormal.z) < WALL_NORMAL_Z_MAX;
			st.armBoosting = cs.isBoosting;
			st.armForwardSpeed = forwardSpeed;
			st.armZ = cs.pos.z;
			st.maxZSinceArm = cs.pos.z;
			st.landed = false;
			st.landFront = st.landBack = false;
			st.landLeftBack = st.landRightBack = false;
			st.landForwardSpeed = 0;
		}

		// While a candidate is armed, capture the first landing wheel config, then
		// confirm the ground-cancel (isOnGround) or give up.
		if (st.armed) {
			if (cs.pos.z > st.maxZSinceArm)
				st.maxZSinceArm = cs.pos.z;

			// First tick after arming where any wheel makes contact = the touchdown.
			if (!st.landed && (frontContact || backContact)) {
				st.landed = true;
				st.landFront = frontContact;
				st.landBack = backContact;
				st.landLeftBack = leftBack;
				st.landRightBack = rightBack;
				st.landForwardSpeed = forwardSpeed;
			}

			const bool cancelled = cs.isOnGround; // 3+ wheels touching
			const bool tooLong = ((int)_tick - st.armTick) > CANCEL_WINDOW_TICKS;
			const bool climbed = (st.maxZSinceArm - st.armZ) > MAX_RISE_UU;

			if (cancelled) {
				// Use the landing speed if we captured one, else the arm speed.
				const float dashSpeed = st.landed ? st.landForwardSpeed : st.armForwardSpeed;
				const bool isDash = !climbed && dashSpeed >= MIN_DASH_SPEED;
				if (isDash) {
					// Classify the family from the first-contact wheel config; fall back
					// to the pitch recorded at arm time when the touchdown was ambiguous
					// (e.g. all four wheels touched on the same tick).
					bool isWaveFamily, isGroundPatch;
					if (st.landBack && !st.landFront) {
						isWaveFamily = true;  isGroundPatch = false;
					} else if (st.landFront && !st.landBack) {
						isWaveFamily = false; isGroundPatch = true;
					} else if (st.landBack && st.landFront) {
						isWaveFamily  = st.armPitchUp;
						isGroundPatch = st.armPitchDown && !st.armPitchUp;
					} else { // no wheel captured at landing (shouldn't happen if isOnGround)
						isWaveFamily  = st.armPitchUp;
						isGroundPatch = st.armPitchDown && !st.armPitchUp;
					}

					if (isWaveFamily) {
						// Back-wheel landing: wave-dash family.
						st.pendingBits |= st.armWall ? DASH_WALL : DASH_WAVE;

						// Zap: a wave dash that immediately followed a nose-down landing
						// that was popped with a micro-jump. Consume the flag so a single
						// micro-jump press can't fire multiple zaps.
						if (st.noseDownJumpPress
							&& ((int)_tick - st.lastNoseDownTick) <= ZAP_WINDOW_TICKS) {
							st.pendingBits |= DASH_ZAP;
							st.noseDownJumpPress = false;
						}

						// Myth: alternating single-side back-wheel dashes.
						const bool singleSide = (st.landLeftBack != st.landRightBack);
						int side = st.landLeftBack ? 1 : (st.landRightBack ? 2 : 0);
						if (singleSide && side != 0
							&& ((int)_tick - st.lastDashTick) <= MYTH_LINK_TICKS
							&& side != st.lastDashSide) {
							st.mythRun += 1;
						} else if (singleSide && side != 0) {
							st.mythRun = 1;
						} else {
							st.mythRun = 0;
						}
						if (st.mythRun >= MYTH_MIN_RUN)
							st.pendingBits |= DASH_MYTH;
						if (side != 0) {
							st.lastDashTick = (int)_tick;
							st.lastDashSide = side;
						}
					} else if (isGroundPatch) {
						// Front-wheel-only landing: ground patch (nose-down dodge cancel).
						st.pendingBits |= DASH_GROUND_PATCH;
						st.mythRun = 0;
					}
					// Otherwise: flat, low-speed, or ambiguous -> not a dash.
				}
				st.armed = false;
			} else if (tooLong || climbed) {
				// Real takeoff / aerial flip: not a dash.
				st.armed = false;
			}
		}

		st.wasFlipping = cs.isFlipping;
		st.wasOnGround = cs.isOnGround;
		st.prevJump = jumpInput;
		_tick += 1;
	}

} // namespace RLGSC
