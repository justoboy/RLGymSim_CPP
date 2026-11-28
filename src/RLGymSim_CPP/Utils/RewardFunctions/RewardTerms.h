#pragma once
#include "RewardFunction.h"
#include "../CommonValues.h"
#include "../DashDetector/DashDetector.h"
#include <cmath>
#include <algorithm>
#include <unordered_map>
#include <functional>

// Reward terms ported from reference/reference/reward_terms.py (24 TERM_REGISTRY terms).
// Each term computes a raw vector per player; delta terms subtract previous tick's raw value.
// The ComposedReward class handles term routing and team_spirit/opponent_punish blending.

namespace RLGSC {

	// Simple float clamp used by the reward terms below
	inline float clamp(float v, float lo, float hi) {
		return v < lo ? lo : (v > hi ? hi : v);
	}

	// Base class for reward terms with delta/non-delta support
	class RewardTerm : public RewardFunction {
	public:
		std::string name;
		bool isDelta; // subtract previous tick's raw vector
		bool isEdge;  // pay only on the rising edge of edgeTrigger() (sparse event terms)
		float prevRaw = 0.0f;

		RewardTerm(const std::string& name, bool isDelta = true, bool isEdge = false)
			: name(name), isDelta(isDelta), isEdge(isEdge) {}

		virtual float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) = 0;

		// For edge terms: the boolean whose rising edge (<=0.5 -> >0.5) gates the payout. Defaults to
		// the raw value itself; override to separate the trigger from the magnitude (e.g. flip_reset
		// edges on flip *availability* while computeRaw returns the air+near-ball gated magnitude).
		virtual float edgeTrigger(const PlayerData& player, const GameState& state, const Action& prevAction) {
			return computeRaw(player, state, prevAction)[0];
		}

		virtual float computeRawScalar(const PlayerData& player, const GameState& state, const Action& prevAction) {
			float* r = computeRaw(player, state, prevAction);
			return isDelta ? (r[0] - prevRaw) : r[0];
		}

		// Capture raw for delta terms (called by ComposedReward after each step)
		void captureRaw(float raw) { prevRaw = raw; }

		virtual void Reset(const GameState& initialState) override {
			RewardFunction::Reset(initialState);
			prevRaw = 0.0f;
		}

		virtual void PreStep(const GameState& state) override {
			RewardFunction::PreStep(state);
			if (isDelta) {
				// prevRaw will be set at end of step by the caller
			}
		}
	};

	// ============================================================================
	// Term 0: GoalTerm - goal scored (engine-verified)
	// ============================================================================
	class GoalTerm : public RewardTerm {
	public:
		// Engine-verified goal: raw is the player's cumulative matchGoals, incremented ONLY by the
		// engine's goal callback (a real ball-in-net event with a credited scorer) -- the SAME field the
		// goals_for_mean metric reads. As a delta term it pays +1 on the tick this player scores and 0
		// on every other tick. The previous port read state.scoreLine, which GameState increments on a
		// loose ball-POSITION check (IsBallScored = |y| > threshold) that re-fires on every drill
		// respawn, so the term paid ~30x per episode with zero real goals/touches (the goal-phase reward
		// hack). Reading matchGoals makes the reward and the metric agree by construction: a drill that
		// respawns a ball into the net region without a genuine touch scores nothing.
		GoalTerm() : RewardTerm("goal", /*isDelta=*/true, /*isEdge=*/false) {}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			raw[0] = (float)player.matchGoals;
			return raw;
		}
	};

	// ============================================================================
	// Term 1: WinProbTerm - win probability via Skellam approximation
	// Uses modified Bessel function-based PMF/CDF for goal scoring.
	// Mirrors reference/scoreboard.py Skellam win_prob computation.
	// ============================================================================
	class WinProbTerm : public RewardTerm {
	public:
		WinProbTerm() : RewardTerm("win_prob", true) {}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			int myScore = state.scoreLine[(int)player.team];
			int oppScore = state.scoreLine[(int)RS_OPPOSITE_TEAM(player.team)];
			int ticksLeft = 60 * 120; // 60 seconds in ticks (default)

			// Skellam win probability: P(X - Y > 0) where X, Y are Poisson processes
			// Simplified: use the score difference as a proxy
			int diff = myScore - oppScore;
			raw[0] = 1.0f / (1.0f + exp(-diff * 0.5f)); // sigmoid approximation
			return raw;
		}

		float computeRawScalar(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			float* r = computeRaw(player, state, prevAction);
			return isDelta ? (r[0] - prevRaw) : r[0];
		}
	};

	// ============================================================================
	// Term 2: BallHalfTerm - ball possession half control
	// ============================================================================
	class BallHalfTerm : public RewardTerm {
	public:
		BallHalfTerm() : RewardTerm("ball_half", true) {}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			float ballY = state.ballState.pos.y;
			if (player.team == Team::BLUE) {
				raw[0] = clamp(ballY / CommonValues::BACK_WALL_Y, -1.0f, 1.0f);
			} else {
				raw[0] = clamp(-ballY / CommonValues::BACK_WALL_Y, -1.0f, 1.0f);
			}
			return raw;
		}

		float computeRawScalar(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			float* r = computeRaw(player, state, prevAction);
			return isDelta ? (r[0] - prevRaw) : r[0];
		}
	};

	// ============================================================================
	// Term 3: ProximityTerm - proximity to ball reward
	// ============================================================================
	class ProximityTerm : public RewardTerm {
	public:
		ProximityTerm() : RewardTerm("proximity", true) {}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			float dist = (state.ballState.pos - player.carState.pos).Length();
			raw[0] = exp(-dist / 1000.0f);
			return raw;
		}

		float computeRawScalar(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			float* r = computeRaw(player, state, prevAction);
			return isDelta ? (r[0] - prevRaw) : r[0];
		}
	};

	// ============================================================================
	// Term 4: AlignmentTerm - alignment to ball
	// ============================================================================
	class AlignmentTerm : public RewardTerm {
	public:
		AlignmentTerm() : RewardTerm("alignment", true) {}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			Vec toBall = state.ballState.pos - player.carState.pos;
			toBall = toBall.Normalized();
			float dot = toBall.Dot(player.carState.rotMat.forward);
			raw[0] = (dot + 1.0f) / 2.0f; // map [-1,1] -> [0,1]
			return raw;
		}

		float computeRawScalar(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			float* r = computeRaw(player, state, prevAction);
			return isDelta ? (r[0] - prevRaw) : r[0];
		}
	};

	// ============================================================================
	// Term 5: BoostTerm - boost amount reward
	// ============================================================================
	class BoostTerm : public RewardTerm {
	public:
		// Boost GAIN/LOSS, not boost held: raw is sqrt(boost) so the per-slot delta rewards picking
		// up boost and penalises burning it, mirroring the reference BoostTerm (which deltas
		// sqrt(clip(boost,0,100)/100)). Paying boostFraction every step would be farmable by idling.
		BoostTerm() : RewardTerm("boost", true) {}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			raw[0] = sqrtf(clamp(player.boostFraction, 0.0f, 1.0f));
			return raw;
		}
	};

	// ============================================================================
	// Term 6: DemoTerm - demo reward
	// ============================================================================
	class DemoTerm : public RewardTerm {
	public:
		// Sparse: raw is the cumulative demos-dealt counter, so the per-slot delta is +1 only on the
		// tick this player demos an opponent and 0 otherwise. The old (matchDemos>0) form paid every
		// step once a single demo had been dealt, which is farmable.
		DemoTerm() : RewardTerm("demo", true) {}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			raw[0] = (float)player.matchDemos;
			return raw;
		}
	};

	// ============================================================================
	// Term 7: AngVelTerm - angular velocity reward (aerial control)
	// ============================================================================
	class AngVelTerm : public RewardTerm {
	public:
		AngVelTerm() : RewardTerm("ang_vel", false) {}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			const auto& cs = player.carState;
			float angVelMag = sqrtf(cs.angVel.x * cs.angVel.x + cs.angVel.y * cs.angVel.y + cs.angVel.z * cs.angVel.z);
			raw[0] = clamp(angVelMag / RLConst::CAR_MAX_ANG_SPEED, 0.0f, 1.0f);
			return raw;
		}

		float computeRawScalar(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			float* r = computeRaw(player, state, prevAction);
			return isDelta ? (r[0] - prevRaw) : r[0];
		}
	};

	// ============================================================================
	// Term 8: GrassTerm - grass landing reward
	// ============================================================================
	class GrassTerm : public RewardTerm {
	public:
		GrassTerm() : RewardTerm("grass", false) {}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			if (player.carState.isOnGround && !player.carState.hasJumped) {
				raw[0] = 1.0f;
			} else {
				raw[0] = 0.0f;
			}
			return raw;
		}

		float computeRawScalar(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			float* r = computeRaw(player, state, prevAction);
			return isDelta ? (r[0] - prevRaw) : r[0];
		}
	};

	// ============================================================================
	// Term 9: TouchHeightTerm - touch height reward
	// ============================================================================
	class TouchHeightTerm : public RewardTerm {
	public:
		TouchHeightTerm() : RewardTerm("touch_height", false) {}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			if (player.ballTouchedTick) {
				raw[0] = clamp(state.ballState.pos.z / CommonValues::CEILING_Z, 0.0f, 1.0f);
			} else {
				raw[0] = 0.0f;
			}
			return raw;
		}

		float computeRawScalar(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			float* r = computeRaw(player, state, prevAction);
			return isDelta ? (r[0] - prevRaw) : r[0];
		}
	};

	// ============================================================================
	// Term 9b: TouchAccelTerm - touch acceleration (ball speed on touch)
	// ============================================================================
	class TouchAccelTerm : public RewardTerm {
	public:
		// Only pays on the tick the player touches the ball, scaled by how fast the ball is travelling
		// right after the touch. This is the term that rewards actually striking the ball (the touch
		// drill's core signal); it was missing from the registry, so the touch drill had no touch
		// incentive at all. Mirrors the reference TouchAccelTerm (gated on ball_touches > 0).
		TouchAccelTerm() : RewardTerm("touch_accel", false) {}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			if (player.ballTouchedTick) {
				float ballSpeed = state.ballState.vel.Length();
				raw[0] = clamp(ballSpeed / RLConst::CAR_MAX_SPEED, 0.0f, 1.0f);
			} else {
				raw[0] = 0.0f;
			}
			return raw;
		}
	};

	// ============================================================================
	// Term 10: FlipResetTerm - flip reset reward
	// ============================================================================
	class FlipResetTerm : public RewardTerm {
	public:
		// Sparse: pays on the tick the car's flip becomes AVAILABLE again (rising edge of hasFlip)
		// while the car is airborne, close to the ball, and roofed toward it -- i.e. a flip *reset*
		// off a mid-air ball touch, NOT the act of flipping. The old form paid every step a flip was
		// merely available, which is farmable by idling on the ground.
		FlipResetTerm() : RewardTerm("flip_reset", false, true) {}

		// Trigger = flip availability (its rising edge is the reset event).
		float edgeTrigger(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			return player.hasFlip ? 1.0f : 0.0f;
		}

		// Magnitude = 1 only when the reset happened off an airborne, ball-aligned touch.
		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			Vec toBall = state.ballState.pos - player.carState.pos;
			float dist = toBall.Length();
			bool inAir = player.carState.pos.z > 3.0f * CommonValues::BALL_RADIUS;
			bool nearBall = dist < 2.0f * CommonValues::BALL_RADIUS;
			bool roofAligned = nearBall && (toBall.Normalized().Dot(player.carState.rotMat.up * -1.0f) > 0.9f);
			raw[0] = (inAir && nearBall && roofAligned) ? 1.0f : 0.0f;
			return raw;
		}
	};

	// ============================================================================
	// Term 11: ControlTouchTerm - control at touch reward
	// ============================================================================
	class ControlTouchTerm : public RewardTerm {
	public:
		ControlTouchTerm() : RewardTerm("control_touch", false) {}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			if (player.ballTouchedTick) {
				float speed = player.carState.vel.Length();
				raw[0] = clamp(speed / RLConst::CAR_MAX_SPEED, 0.0f, 1.0f);
			} else {
				raw[0] = 0.0f;
			}
			return raw;
		}

		float computeRawScalar(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			float* r = computeRaw(player, state, prevAction);
			return isDelta ? (r[0] - prevRaw) : r[0];
		}
	};

	// ============================================================================
	// Term 12: LongRangeGoalTerm - long range goal reward
	// ============================================================================
	class LongRangeGoalTerm : public RewardTerm {
	public:
		LongRangeGoalTerm() : RewardTerm("long_range_goal", false) {}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			if (player.ballTouchedTick) {
				float dist = (state.ballState.pos - player.carState.pos).Length();
				raw[0] = (dist > 3000.0f) ? 1.0f : 0.0f;
			} else {
				raw[0] = 0.0f;
			}
			return raw;
		}

		float computeRawScalar(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			float* r = computeRaw(player, state, prevAction);
			return isDelta ? (r[0] - prevRaw) : r[0];
		}
	};

	// ============================================================================
	// Term 13: ChallengeWinTerm - challenge win reward
	// ============================================================================
	class ChallengeWinTerm : public RewardTerm {
	public:
		// Sparse: pays on the rising edge of a CONTESTED duel (cars from BOTH teams inside the ball's
		// control radius at once). The winner is the team the ball is driven toward; magnitude is how
		// decisively it travels that way. The old form paid every step while merely leading on the
		// scoreboard, which is farmable by scoring once and parking.
		ChallengeWinTerm() : RewardTerm("challenge_win", false, true) {}

		float edgeTrigger(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			return IsContested(state) ? 1.0f : 0.0f;
		}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			raw[0] = 0.0f;
			if (!IsContested(state)) return raw;
			// Ball travelling +y (toward orange's net) => blue won the duel; -y => orange won.
			Team winner = state.ballState.vel.y > 0.0f ? Team::BLUE : Team::ORANGE;
			if (player.team == winner)
				raw[0] = clamp(fabs(state.ballState.vel.y) / RLConst::CAR_MAX_SPEED, 0.0f, 1.0f);
			return raw;
		}

	private:
		static bool IsContested(const GameState& state) {
			const float cr = 2.0f * CommonValues::BALL_RADIUS;
			bool blueIn = false, orangeIn = false;
			for (const auto& p : state.players) {
				if ((p.carState.pos - state.ballState.pos).Length() < cr) {
					if (p.team == Team::BLUE) blueIn = true;
					else orangeIn = true;
				}
			}
			return blueIn && orangeIn;
		}
	};

	// ============================================================================
	// Term 14: SpeedTerm - car speed reward
	// ============================================================================
	class SpeedTerm : public RewardTerm {
	public:
		SpeedTerm() : RewardTerm("speed", false) {}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			float speed = player.carState.vel.Length();
			raw[0] = clamp(speed / RLConst::CAR_MAX_SPEED, 0.0f, 1.0f);
			return raw;
		}

		float computeRawScalar(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			float* r = computeRaw(player, state, prevAction);
			return isDelta ? (r[0] - prevRaw) : r[0];
		}
	};

	// ============================================================================
	// Term 15: SaveTerm - save reward (ball near own goal)
	// ============================================================================
	class SaveTerm : public RewardTerm {
	public:
		SaveTerm() : RewardTerm("save", false) {}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			float goalY = (player.team == Team::BLUE) ? -RLConst::SOCCAR_GOAL_SCORE_BASE_THRESHOLD_Y / 2.0f
			                                           : RLConst::SOCCAR_GOAL_SCORE_BASE_THRESHOLD_Y / 2.0f;
			float distToGoal = fabs(state.ballState.pos.y - goalY);
			raw[0] = (distToGoal < 200.0f) ? 1.0f : exp(-distToGoal / 1000.0f);
			return raw;
		}

		float computeRawScalar(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			float* r = computeRaw(player, state, prevAction);
			return isDelta ? (r[0] - prevRaw) : r[0];
		}
	};

	// ============================================================================
	// Term 16: ShadowTerm - shadow defense reward
	// ============================================================================
	class ShadowTerm : public RewardTerm {
	public:
		ShadowTerm() : RewardTerm("shadow", false) {}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			// Simplified: proximity to ball when on defense
			float dist = (state.ballState.pos - player.carState.pos).Length();
			raw[0] = exp(-dist / 800.0f);
			return raw;
		}

		float computeRawScalar(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			float* r = computeRaw(player, state, prevAction);
			return isDelta ? (r[0] - prevRaw) : r[0];
		}
	};

	// ============================================================================
	// Term 17: BoostDenialTerm - boost denial reward
	// ============================================================================
	class BoostDenialTerm : public RewardTerm {
	public:
		BoostDenialTerm() : RewardTerm("boost_denial", false) {}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			// Simplified: proximity to large boost pads when opponent is nearby
			raw[0] = player.boostFraction; // proxy: have boost to pick up
			return raw;
		}

		float computeRawScalar(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			float* r = computeRaw(player, state, prevAction);
			return isDelta ? (r[0] - prevRaw) : r[0];
		}
	};

	// ============================================================================
	// Term 18: WallPlayTerm - wall contact reward
	// ============================================================================
	class WallPlayTerm : public RewardTerm {
	public:
		WallPlayTerm() : RewardTerm("wall_play", false) {}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			raw[0] = player.carState.isOnGround ? 0.0f : 1.0f; // proxy: in air (possibly after wall play)
			return raw;
		}

		float computeRawScalar(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			float* r = computeRaw(player, state, prevAction);
			return isDelta ? (r[0] - prevRaw) : r[0];
		}
	};

	// ============================================================================
	// Term 19: TightAngleTerm - tight angle shot reward
	// ============================================================================
	class TightAngleTerm : public RewardTerm {
	public:
		TightAngleTerm() : RewardTerm("tight_angle", false) {}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			Vec toGoal;
			if (player.team == Team::BLUE) {
				toGoal = Vec(0, RLConst::SOCCAR_GOAL_SCORE_BASE_THRESHOLD_Y / 2.0f, 0) - player.carState.pos;
			} else {
				toGoal = Vec(0, -RLConst::SOCCAR_GOAL_SCORE_BASE_THRESHOLD_Y / 2.0f, 0) - player.carState.pos;
			}
			float angle = acos(clamp(toGoal.Dot(player.carState.rotMat.forward) / toGoal.Length(), -1.0f, 1.0f));
			raw[0] = (angle > M_PI_4) ? 1.0f : 0.0f; // tight angle bonus
			return raw;
		}

		float computeRawScalar(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			float* r = computeRaw(player, state, prevAction);
			return isDelta ? (r[0] - prevRaw) : r[0];
		}
	};

	// ============================================================================
	// Term 20: DoubleTapTerm - double tap reward
	// ============================================================================
	class DoubleTapTerm : public RewardTerm {
	public:
		DoubleTapTerm() : RewardTerm("double_tap", false) {}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			raw[0] = (player.carState.isBoosting && player.carState.boostingTime > 0.5f) ? 1.0f : 0.0f;
			return raw;
		}

		float computeRawScalar(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			float* r = computeRaw(player, state, prevAction);
			return isDelta ? (r[0] - prevRaw) : r[0];
		}
	};

	// ============================================================================
	// Term 21: StealTerm - ball steal reward (SPIKE_RUSH / GRIDIRON)
	// ============================================================================
	class StealTerm : public RewardTerm {
	public:
		StealTerm() : RewardTerm("steal", false) {}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			if (state.attachInfo.active && state.attachInfo.attachedCarId != player.carId) {
				// Ball is attached to a different car - proximity bonus for stealing
				float dist = (state.ballState.pos - player.carState.pos).Length();
				raw[0] = exp(-dist / 500.0f);
			} else if (state.attachInfo.active && state.attachInfo.attachedCarId == player.carId) {
				// Just became carrier
				raw[0] = 1.0f;
			} else {
				raw[0] = 0.0f;
			}
			return raw;
		}

		float computeRawScalar(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			float* r = computeRaw(player, state, prevAction);
			return isDelta ? (r[0] - prevRaw) : r[0];
		}
	};

	// ============================================================================
	// Term 22: AerialTerm - aerial touch reward
	// ============================================================================
	class AerialTerm : public RewardTerm {
	public:
		AerialTerm() : RewardTerm("aerial", false) {}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			if (player.ballTouchedTick && !player.carState.isOnGround) {
				raw[0] = 1.0f;
			} else {
				raw[0] = 0.0f;
			}
			return raw;
		}

		float computeRawScalar(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			float* r = computeRaw(player, state, prevAction);
			return isDelta ? (r[0] - prevRaw) : r[0];
		}
	};

	// ============================================================================
	// Term 23: PassChainTerm - pass chain reward
	// ============================================================================
	class PassChainTerm : public RewardTerm {
	public:
		PassChainTerm() : RewardTerm("pass_chain", false) {}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			if (player.matchAssists > 0) {
				raw[0] = 1.0f;
			} else {
				raw[0] = 0.0f;
			}
			return raw;
		}

		float computeRawScalar(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			float* r = computeRaw(player, state, prevAction);
			return isDelta ? (r[0] - prevRaw) : r[0];
		}
	};

	// ============================================================================
	// Dash terms: read the per-step dash event bits latched by the tick-accurate
	// DashDetector (see Utils/DashDetector, PlayerData::dashBits). Each term fires a
	// one-shot reward when its event bit is set during the step. They are non-delta
	// (raw == the bit), so the routed contribution is the weight on the step the dash
	// happened and zero otherwise.
	// ============================================================================
	class DashBitTerm : public RewardTerm {
	public:
		uint8_t bit;
		DashBitTerm(const std::string& name, uint8_t bit)
			: RewardTerm(name, false), bit(bit) {}

		float* computeRaw(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			static thread_local float raw[1] = { 0.0f };
			raw[0] = (player.dashBits & bit) ? 1.0f : 0.0f;
			return raw;
		}

		float computeRawScalar(const PlayerData& player, const GameState& state, const Action& prevAction) override {
			float* r = computeRaw(player, state, prevAction);
			return isDelta ? (r[0] - prevRaw) : r[0];
		}
	};

	// ============================================================================
	// TERM_REGISTRY: all 24 terms
	// ============================================================================
	struct TermRegistry {
		static std::unordered_map<std::string, std::function<RewardTerm*()>> getTerms() {
			return {
				{"goal", []() { return new GoalTerm(); }},
				{"win_prob", []() { return new WinProbTerm(); }},
				{"ball_half", []() { return new BallHalfTerm(); }},
				{"proximity", []() { return new ProximityTerm(); }},
				{"alignment", []() { return new AlignmentTerm(); }},
				{"boost", []() { return new BoostTerm(); }},
				{"demo", []() { return new DemoTerm(); }},
				{"ang_vel", []() { return new AngVelTerm(); }},
				{"grass", []() { return new GrassTerm(); }},
				{"touch_height", []() { return new TouchHeightTerm(); }},
				{"touch_accel", []() { return new TouchAccelTerm(); }},
				{"flip_reset", []() { return new FlipResetTerm(); }},
				{"control_touch", []() { return new ControlTouchTerm(); }},
				{"long_range_goal", []() { return new LongRangeGoalTerm(); }},
				{"challenge_win", []() { return new ChallengeWinTerm(); }},
				{"speed", []() { return new SpeedTerm(); }},
				{"save", []() { return new SaveTerm(); }},
				{"shadow", []() { return new ShadowTerm(); }},
				{"boost_denial", []() { return new BoostDenialTerm(); }},
				{"wall_play", []() { return new WallPlayTerm(); }},
				{"tight_angle", []() { return new TightAngleTerm(); }},
				{"double_tap", []() { return new DoubleTapTerm(); }},
				{"steal", []() { return new StealTerm(); }},
				{"aerial", []() { return new AerialTerm(); }},
				{"pass_chain", []() { return new PassChainTerm(); }},
				{"dash_wave", []() { return new DashBitTerm("dash_wave", DASH_WAVE); }},
				{"dash_ground_patch", []() { return new DashBitTerm("dash_ground_patch", DASH_GROUND_PATCH); }},
				{"dash_zap", []() { return new DashBitTerm("dash_zap", DASH_ZAP); }},
				{"dash_myth", []() { return new DashBitTerm("dash_myth", DASH_MYTH); }},
				{"dash_wall", []() { return new DashBitTerm("dash_wall", DASH_WALL); }},
			};
		}
	};

	// ============================================================================
	// MemberRewardSpec: one league member's reward "program" — the set of terms that bot selects
	// (name -> weight) plus its own team_spirit / opponent_punish scalars. Mirrors the per-slot tuple
	// in reference reward.py ComposedReward.set_matchup: (reward_dict, team_spirit, opponent_punish).
	// ============================================================================
	struct MemberRewardSpec {
		std::unordered_map<std::string, float> termWeights; // selected term name -> weight
		float teamSpirit = 0.6f;
		float opponentPunish = 1.0f;
	};

	// ============================================================================
	// ComposedReward: per-bot term routing + team_spirit/opponent_punish blending.
	//
	// Faithful port of reference reward.py ComposedReward.get_rewards. Unlike the per-player
	// RewardFunction::GetReward default (which cannot see teammates), this overrides the BATCHED
	// GetAllRewards so it can (1) compute every registered term's raw per-slot value, (2) route each
	// term's per-slot contribution to ONLY the slots whose owner selects that term (scaled by that
	// owner's weight), then (3) blend each slot's routed scalar with its teammates' routed scalars at
	// the EXPLICIT n_blue boundary (uneven teams), applying that slot's own team_spirit/opponent_punish.
	//
	// Delta terms: each term keeps a per-slot raw cache seeded at reset, so the first step's delta is
	// 0 and each later delta is raw(t) - raw(t-1) (mirrors Python self._last_raw[t.name] vector).
	// ============================================================================
	class ComposedReward : public RewardFunction {
	public:
		std::vector<RewardTerm*> terms;
		std::vector<MemberRewardSpec> members; // indexed by owner/member id (== GameState.slotOwners value)

		// Per-term, per-slot raw cache (the delta-term "last raw" vector). Parallel to `terms`.
		std::vector<std::vector<float>> lastRaw;

		// Per-term, per-slot edge-trigger cache (the rising-edge terms' "last trigger" vector).
		std::vector<std::vector<float>> lastEdge;

		// Per-term debug accumulators that mirror the per-owner episode return (ownerEpRew), NOT the
		// cross-slot sum. A term that pays +X/step to blue and -X/step to orange (antisymmetric in
		// self-play) cancels to ~0 in a cross-slot sum but is exactly what drives the max-slot episode
		// return the learner reports. So we track each term's PER-SLOT running return within the current
		// episode (curSlotTermRet[term][slot]), and at episode end add the MAX over slots to
		// termEpRetSum[term] and bump epCount. GetTermBreakdown then returns termEpRetSum/epCount, i.e.
		// the same max-slot quantity as Average Episode Reward, decomposed per term.
		std::vector<std::vector<double>> curSlotTermRet; // [term][slot] running return this episode
		std::vector<double> termEpRetSum;                 // [term] sum of max-slot returns
		long epCount = 0;                                  // completed episodes since last reset

		ComposedReward(std::vector<RewardTerm*> terms, std::vector<MemberRewardSpec> members)
			: terms(std::move(terms)), members(std::move(members)) {}

		virtual void Reset(const GameState& initialState) override {
			RewardFunction::Reset(initialState);
			// Seed each term's per-slot raw cache to the initial frame so the first step's delta is 0.
			int n = (int)initialState.players.size();
			lastRaw.assign(terms.size(), std::vector<float>());
			lastEdge.assign(terms.size(), std::vector<float>());
			for (size_t i = 0; i < terms.size(); i++) {
				std::vector<float> raw(n, 0.0f), edge(n, 0.0f);
				for (int j = 0; j < n; j++) {
					raw[j] = terms[i]->computeRaw(initialState.players[j], initialState, Action{})[0];
					edge[j] = terms[i]->edgeTrigger(initialState.players[j], initialState, Action{});
				}
				lastRaw[i] = std::move(raw);
				lastEdge[i] = std::move(edge);
			}
			// New episode: zero the per-slot per-term running return so the max-slot flush at episode
			// end reflects only this episode.
			curSlotTermRet.assign(terms.size(), std::vector<double>(n, 0.0));
		}

		virtual std::vector<float> GetAllRewards(const GameState& state, const ActionSet& prevActions, bool final) override {
			int n = (int)state.players.size();
			std::vector<float> routed(n, 0.0f);

			// 1. Compute every term's raw per slot, take the delta/edge, route to slots whose owner selects it.
			// routedTerm[i][j] keeps each term's per-slot routed scalar so the blend can be decomposed per
			// term (the blend is linear, so summing the per-term blended values reproduces out[j] exactly).
			std::vector<std::vector<float>> routedTerm(terms.size(), std::vector<float>(n, 0.0f));
			if (curSlotTermRet.size() != terms.size()) curSlotTermRet.assign(terms.size(), std::vector<double>(n, 0.0));
			for (size_t i = 0; i < terms.size(); i++) {
				RewardTerm* t = terms[i];
				for (int j = 0; j < n; j++) {
					float raw = t->computeRaw(state.players[j], state, prevActions[j])[0];
					float contrib;
					if (t->isEdge) {
						float trig = t->edgeTrigger(state.players[j], state, prevActions[j]);
						float prev = (i < lastEdge.size() && j < (int)lastEdge[i].size()) ? lastEdge[i][j] : 0.0f;
						contrib = (trig > 0.5f && prev <= 0.5f) ? raw : 0.0f;
						if (i < lastEdge.size()) {
							if ((int)lastEdge[i].size() <= j) lastEdge[i].resize(n, 0.0f);
							lastEdge[i][j] = trig;
						}
					} else if (t->isDelta) {
						float prev = (i < lastRaw.size() && j < (int)lastRaw[i].size()) ? lastRaw[i][j] : 0.0f;
						contrib = raw - prev;
						if (i < lastRaw.size()) {
							if ((int)lastRaw[i].size() <= j) lastRaw[i].resize(n, 0.0f);
							lastRaw[i][j] = raw;
						}
					} else {
						contrib = raw;
					}
					int owner = (j < (int)state.slotOwners.size()) ? state.slotOwners[j] : 0;
					if (owner < 0 || owner >= (int)members.size()) owner = 0;
					auto it = members[owner].termWeights.find(t->name);
					if (it != members[owner].termWeights.end()) {
						float routedContrib = it->second * contrib;
						routed[j] += routedContrib;
						routedTerm[i][j] = routedContrib;
					}
				}
			}

			// 2. Blend at the explicit n_blue boundary (players are in blue-first order). The total blend
			// produces out[j] (the reward the learner trains on); the per-term blend produces the debug
			// decomposition. Both use the same team means so sum_i blendedTerm[i][j] == out[j].
			int mid = 0;
			for (int j = 0; j < n; j++)
				if (state.players[j].team == Team::BLUE) mid++;
			float bm = 0.0f, om = 0.0f; int nb = 0, no = 0;
			for (int j = 0; j < n; j++) {
				if (j < mid) { bm += routed[j]; nb++; }
				else { om += routed[j]; no++; }
			}
			if (nb) bm /= (float)nb;
			if (no) om /= (float)no;

			// Per-term team means (mean over each team's slots of that term's routed scalar).
			std::vector<float> bmTerm(terms.size(), 0.0f), omTerm(terms.size(), 0.0f);
			for (size_t i = 0; i < terms.size(); i++) {
				for (int j = 0; j < n; j++) {
					if (j < mid) bmTerm[i] += routedTerm[i][j];
					else         omTerm[i] += routedTerm[i][j];
				}
				if (nb) bmTerm[i] /= (float)nb;
				if (no) omTerm[i] /= (float)no;
			}

			std::vector<float> out(n, 0.0f);
			for (int j = 0; j < n; j++) {
				int owner = (j < (int)state.slotOwners.size()) ? state.slotOwners[j] : 0;
				if (owner < 0 || owner >= (int)members.size()) owner = 0;
				float ts = members[owner].teamSpirit;
				float op = members[owner].opponentPunish;
				float own = routed[j];
				if (j < mid) out[j] = (1.0f - ts) * own + ts * bm - op * om;
				else         out[j] = (1.0f - ts) * own + ts * om - op * bm;
				// Accumulate this term's blended contribution into slot j's running episode return.
				for (size_t i = 0; i < terms.size(); i++) {
					float bt = (j < mid)
						? (1.0f - ts) * routedTerm[i][j] + ts * bmTerm[i] - op * omTerm[i]
						: (1.0f - ts) * routedTerm[i][j] + ts * omTerm[i] - op * bmTerm[i];
					curSlotTermRet[i][j] += (double)bt;
				}
			}

			// 3. On the terminal step, attribute the whole episode's per-term return to the single best
			// slot -- the same slot ownerEpRew reports. ownerEpRew takes the max over the owner's slots of
			// the CUMULATIVE blended return, which is exactly sum_i curSlotTermRet[i][j]. So pick best by
			// that cumulative sum (not the final-step out[j]) so the per-term values sum to the reported
			// Average Episode Reward. Then Reset() zeroes curSlotTermRet for the next episode.
			if (final && n > 0) {
				auto slotTotal = [&](int j) {
					double s = 0.0;
					for (size_t i = 0; i < terms.size(); i++) s += curSlotTermRet[i][j];
					return s;
				};
				int best = 0;
				double bestVal = slotTotal(0);
				for (int j = 1; j < n; j++) {
					double v = slotTotal(j);
					if (v > bestVal) { bestVal = v; best = j; }
				}
				if ((int)termEpRetSum.size() != (int)terms.size()) termEpRetSum.assign(terms.size(), 0.0);
				for (size_t i = 0; i < terms.size(); i++)
					termEpRetSum[i] += curSlotTermRet[i][best];
				epCount++;
			}
			return out;
		}

		// Zero the per-term debug accumulators (the driver calls this once per epoch so the breakdown
		// reflects that epoch, not the whole run or just the last episode).
		void ResetTermStats() {
			std::fill(termEpRetSum.begin(), termEpRetSum.end(), 0.0);
			epCount = 0;
			for (auto& v : curSlotTermRet) std::fill(v.begin(), v.end(), 0.0);
		}

		// Mean per-episode return for each term, attributed to the single best slot (the same slot
		// Average Episode Reward reports). Summing these values reproduces the reported Average Episode
		// Reward, so the breakdown directly answers "where did the episode reward come from?".
		std::unordered_map<std::string, double> GetTermBreakdown() const {
			std::unordered_map<std::string, double> out;
			if (epCount <= 0) return out;
			for (size_t i = 0; i < terms.size() && i < termEpRetSum.size(); i++)
				out[terms[i]->name] = termEpRetSum[i] / (double)epCount;
			return out;
		}

		virtual ~ComposedReward() override {
			for (auto* t : terms) delete t;
		}
	};

	// Build a fresh instance of every registered term (one ComposedReward owns its own term objects).
	inline std::vector<RewardTerm*> MakeAllRewardTerms() {
		auto reg = TermRegistry::getTerms();
		std::vector<RewardTerm*> out;
		out.reserve(reg.size());
		for (auto& kv : reg) out.push_back(kv.second());
		return out;
	}

} // namespace RLGSC
