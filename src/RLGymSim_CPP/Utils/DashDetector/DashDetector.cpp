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
		// A ground-jump must follow the all-4 nose-down landing within this many ticks
		// to count as the zap "pop". The car stays all-4 grounded for ~5 ticks during
		// the suspension compression (the rebound that makes a zap pop), so the pop
		// edge can legitimately trail the all-4 edge by up to this many ticks. A step-
		// wise bot can only press on a step boundary, so the window must be at least a
		// step wide or the pop is unreachable at higher tickSkip.
		constexpr int    ZAP_POP_WINDOW_TICKS = 6;
		// The all-4 touchdown must follow the last nose-down (front-first compression)
		// tick within this many ticks to count as a zap precursor. The car rotates level
		// as the back wheels come down, so the all-4 edge trails the nose-down window.
		constexpr int    NOSEDOWN_WINDOW_TICKS = 14;
		// A wave dash must arm within this many ticks of the zap pop to count as a zap.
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
		// Dash-speed gate uses HORIZONTAL speed, not the forward-axis projection: a
		// wave dash pitches the car steeply nose-up, which collapses vel.Dot(forward)
		// even though the car keeps all its ground speed. Horizontal speed is the
		// orientation-independent measure that actually distinguishes a fast dash from
		// stationary dodge spam.
		const float horizSpeed = std::sqrt(cs.vel.x * cs.vel.x + cs.vel.y * cs.vel.y);

		// ---- Zap-dash precursor tracking (runs every tick, independent of the dodge arm) ----
		// (a) A nose-DOWN all-4-wheel touchdown (airborne -> grounded transition, not during
		//     an armed dodge or flip) is the compression phase of a zap: the front wheels
		//     compress first, then the back wheels register a tick or two later.
		const bool allFourContact = w[0] && w[1] && w[2] && w[3];
		// Rolling nose-down tracker: the car is nose-down during the FRONT-first
		// compression, before it rotates level as the back wheels come down.
		if (!cs.isOnGround && !cs.isFlipping && pitchZ < -PITCH_DOWN_THRESH)
			st.lastNoseDownTick = (int)_tick;
		// The all-4 WHEEL-CONTACT rising edge (the back wheels registering a tick
		// after the front) is the zap touchdown -- NOT the isOnGround edge, which
		// trips a tick earlier at 3 wheels (the 4th wheel lands one tick later).
		// Counts as a zap precursor if the car was nose-down within the last
		// NOSEDOWN_WINDOW_TICKS (the front-first compression).
		if (allFourContact && !st.prevAllFour && !st.armed && !cs.isFlipping
			&& ((int)_tick - st.lastNoseDownTick) <= NOSEDOWN_WINDOW_TICKS) {
			st.lastNoseDownAll4Tick = (int)_tick;
		}
		st.prevAllFour = allFourContact;
		// (b) A ground-JUMP edge (jump pressed while grounded, not a flip) that follows such
		//     a landing within the pop window is the zap "pop": the suspension rebound plus
		//     downward momentum cancels most of the jump force, popping the front wheels up
		//     while the back wheels stay down -- the nose-up/back-down posture a wave needs.
		if (jumpInput && !st.prevJump && cs.isOnGround && !cs.isFlipping
			&& ((int)_tick - st.lastNoseDownAll4Tick) <= ZAP_POP_WINDOW_TICKS) {
			st.lastZapPopTick = (int)_tick;
			st.lastNoseDownAll4Tick = -1000; // consume: one landing pops once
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
			st.armSpeed = horizSpeed;
			st.armZ = cs.pos.z;
			st.maxZSinceArm = cs.pos.z;
			st.landed = false;
			st.landFront = st.landBack = false;
			st.landLeftBack = st.landRightBack = false;
			st.landSpeed = 0;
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
				st.landSpeed = horizSpeed;
			}

			// A dash is confirmed the moment the LEADING wheels make first contact
			// (st.landed), NOT when isOnGround (3+ wheels) trips. A wave dash rides two
			// back wheels and a ground patch two front wheels; both BOUNCE and never reach
			// 3-wheel contact, so isOnGround would never fire. The aerial-flip negative
			// case is still excluded by the climbed/speed checks below.
			const bool cancelled = st.landed;
			const bool tooLong = ((int)_tick - st.armTick) > CANCEL_WINDOW_TICKS;
			const bool climbed = (st.maxZSinceArm - st.armZ) > MAX_RISE_UU;

			if (cancelled) {
				// Use the landing speed if we captured one, else the arm speed.
				const float dashSpeed = st.landed ? st.landSpeed : st.armSpeed;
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

						// Zap: a wave dash that immediately chained out of a zap "pop"
						// (a nose-down all-4-wheel landing that was ground-jumped). The pop
						// leaves the car in the nose-up/back-down posture, so the wave dash's
						// ARM tick lands within a few ticks of the pop tick. Consume the
						// marker so one pop can't spawn multiple zaps.
						if (((int)st.armTick - st.lastZapPopTick) <= ZAP_WINDOW_TICKS
							&& st.armTick > st.lastZapPopTick) {
							st.pendingBits |= DASH_ZAP;
							st.lastZapPopTick = -1000;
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
						// This is its own dash type; it is NOT the zap precursor (a zap is
						// ground-JUMPED off an all-4 nose-down landing, not flip-cancelled).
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
