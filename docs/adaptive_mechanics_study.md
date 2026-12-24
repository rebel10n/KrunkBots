# KrunkNative Adaptive Mechanics Study and Decision Document

Date: 2026-12-24
Target game: KrunkNative (`https://rust.krunk.io/`), browser FPS (WASM client, C11/Rust server, 47 concurrent lobbies on edge `172.16.5.10`, 47 official map JSONs, 38 modes with 10 harness-ready active and 28 blocked).
Related docs:
- `/home/dev/src/krunkbots/docs/skill_gap.json` and `/home/dev/src/krunkbots/docs/skill_gap.md`
- `/home/dev/src/krunkbots/docs/metrics_spec.md`
- `/home/dev/src/krunkbots/docs/modes_matrix.json`
- `/home/dev/src/krunkbots/docs/game_study.md`
- `/home/dev/src/KrunkNative/shared/src/bots.c` and `/home/dev/src/KrunkNative/shared/include/bots.h`

## Executive Summary

Master's constraint is clear: do not make KrunkNative feel overly adaptive or manipulated, but use the specific adaptiveness mechanics proven to protect new players and keep lobbies fair.

1. **Top 5 mechanisms to build**:
   - Between-match Glicko-2 skill rating (`mu`, `rd`, `sigma`) with a capped individual performance term for fast smurf graduation.
   - Short Orientation Bracket (matches 1-3, early exit on 1 win or K/D >= 1.5) using clamped Tier 0 bots (`difficulty = 0.65`, `accuracy = 30`) and zero tutorial wall.
   - Four-tier discrete bot ladder frozen per match, using the upcoming squad coordination layer (roles, trades, rotations) as the Tier 2-3 difficulty lever instead of aimbot accuracy (> 70% accuracy is banned).
   - Ping-first, time-stepped matchmaking widening (`0-5 s` tight, `5-10 s` medium, `10-15 s` wide, `>= 15 s` bot-backfilled lobby at player tier) with a hard wall keeping Orientation players out of veteran lobbies.
   - Line-of-sight (LoS) excluded weighted spawn scoring across all 47 official maps (no revenge spawns, no visible invulnerability shields).
2. **Top 5 mechanisms to refuse**:
   - Mid-match bot difficulty shifts or score-driven rubber banding.
   - Hidden newcomer damage/health boosts, deathstreaks, or skill-based hit-registration/aim-assist scaling.
   - Engagement-Optimized Matchmaking (EOMM) loss-streak/win-streak rigging.
   - Scoreboard deception (faking bot pings, hiding bot tags while running robotic `imperfection_rate = 0.000` movement, or inflating fake stats).
   - Mandatory unskippable single-player tutorials before first multiplayer shot.

---

## 1. The Mechanism Catalogue

Every adaptiveness mechanism used in competitive shooters, grouped by what it adapts. Evidence ratings use four plain labels: **Strong** (large live A/B test or peer-reviewed evaluation on real game telemetry), **Moderate** (published engineering telemetry or offline simulation with clear caveats), **Weak / Unpublished** (widely shipped in industry without published controlled retention numbers), or **Negative** (documented player backlash or competitive-integrity harm).

| Group | Mechanism | What it does | Who uses it | Measurable effect | Evidence verdict |
| --- | --- | --- | --- | --- | --- |
| Opponent difficulty | Skill-Based Matchmaking (SBMM / MMR grouping) | Groups humans by estimated skill and balances teams at intermission. | Call of Duty, Halo, Valorant, CS2, Overwatch 2, Apex Legends, Fortnite | Activision July 2024 MWIII A/B test: loosening skill dropped 14-day return rate for 90% of players and raised mid-match quits for 80%; only top 10% returned more. | **Strong** (supports between-match SBMM with ping priority) |
| Opponent difficulty | Bayesian / Glicko-2 uncertainty tracking (`RD` / `sigma`) | Tracks skill confidence so new or returning accounts calibrate fast and veterans stay stable. | Valve (Dota 2 Patch 7.33, CS2 Premier), Microsoft (Halo 5 TrueSkill 2), Riot (Valorant hidden MMR) | TrueSkill 2 raised Halo 5 match-outcome prediction accuracy from 52% to 68% (Minka et al., 2018). | **Strong** (supports Glicko-2 / TrueSkill-style rating) |
| Opponent difficulty | Orientation / bot-heavy onboarding lobbies | Places brand-new accounts in bot-majority lobbies until a graduation bar is met. | Apex Legends (Orientation Matches: 1 win or 3 top-5s), Fortnite (Chapter 2+ bot lobbies), PUBG, CoD Mobile | Prevents immediate 0-kill blowout churn in early matches; exact retention lift % is not publicly disclosed by Epic or Respawn. | **Weak / Unpublished** (strong industry adoption, must measure locally) |
| Opponent difficulty | Tiered bot backfill (static per match) | Fills empty lobby slots with bots matched to lobby skill tier; replaces bots as humans join. | KrunkNative (`bot_quota 8`), Fortnite, TF2, CS2 casual | Keeps queue times near zero and maintains active lobby density; retention lift depends on human-likeness and fair tiering. | **Weak / Unpublished** (operationally required for 47-lobby browser FPS) |
| Opponent difficulty | Squad coordination as difficulty lever | Scales tactical behavior (roles, 3 s trades, crossfires, rotations) at higher tiers instead of raw aimbot accuracy. | CS2/L4D/F.E.A.R.-style AI design, upcoming KrunkNative squad layer | Raises effective challenge without unnatural 1-frame aim snaps; no published competitive FPS retention A/B study. | **Weak / Unpublished** (strong design rationale, test in harness) |
| Opponent difficulty | Engagement-Optimized Matchmaking (EOMM) | Pairs players to minimize predicted churn based on recent win/loss streaks (e.g., breaking L-L-L streaks). | Studied by EA (Chen et al., 2017); denied in live competitive titles after backlash | Offline EA PvP simulation showed +0.3% to +1.1% per-round retention vs SkillMM (~15% over 20 rounds in simulation). No live FPS A/B published; severe trust backlash when suspected. | **Moderate (offline) / Negative (trust)** (refuse) |
| Opponent difficulty | Mid-match Dynamic Difficulty Adjustment (DDA) | Changes bot aim, reaction time, or damage mid-match based on live score differential. | Single-player / co-op (Left 4 Dead AI Director, Resident Evil 4); patented by EA (US10857468B2) | Effective in co-op pacing (Booth, 2009) and single-player progression spikes (Xue et al., 2017); triggers severe backlash and "scripting" accusations in competitive PvP (Zajonc v. EA, 2020-2021). | **Negative in PvP** (refuse) |
| Map and mode selection | Beginner map-pool weighting | Restricts or weights early matches toward readable, medium-cover maps with predictable lanes. | Apex Legends (Orientation on King's Canyon), Valorant (map rotation pools) | Reduces disorientation and early spawn deaths; no public controlled retention % isolated from bot lobbies. | **Weak / Unpublished** (low risk, easy to A/B test) |
| Map and mode selection | Mode gating for new accounts | Locks high-punishment or complex modes (ranked, 1-life elimination) behind a match count or level gate. | Valorant (level 20 for Ranked), Apex Legends (Orientation gate), CS2 (Prime / level gate) | Reduces smurfing and prevents beginners from entering 1-life modes before learning controls. | **Moderate** (standard anti-smurf and onboarding practice) |
| Matchmaker widening | Time-stepped skill and ping backoff | Starts with tight skill/ping bounds, then expands skill faster than ping after fixed second thresholds. | Call of Duty (Activision 2024), Overwatch 2 (Blizzard), Halo (Josh Menke GDC talks) | Prevents infinite queues while preserving connection quality; overly aggressive widening creates stomps in off-peak hours. | **Moderate** (standard operational architecture) |
| Matchmaker widening | Intermission team balancing | Splits an already-formed lobby into balanced teams using skill ratings and party constraints. | Call of Duty, Overwatch 2 (role deltas), Halo | Cuts team blowouts without increasing queue wait time. | **Moderate** (low cost, zero trust downside) |
| Spawn placement | LoS-excluded weighted spawn scoring | Scores spawn nodes by enemy distance, teammate proximity, and hard Line-of-Sight raycast disqualification. | Halo, Call of Duty, Quake Live | Prevents instant spawn-kills and preserves readable map flow. | **Moderate** (core competitive FPS hygiene) |
| Spawn placement | Revenge / squad-proximity spawns | Spawns dead players close to teammates or near their killer to maximize action pace. | Call of Duty (squad spawns on compact maps like Shipment) | Increases engagements per minute but breaks map control and causes widely resented back-stabs. | **Negative** (refuse) |
| Spawn placement | Timed spawn protection (invulnerability) | Grants 1-3 s damage immunity after spawning. | Classic arena shooters, some browser FPS modes | Stops instant spawn-kills, but obvious invulnerability in active gunfights causes rage when headshots deal 0 damage. | **Negative if visible in combat** (use LoS spawns instead) |
| Loadout and combat assistance | Hidden newcomer damage / health boost | Secretly buffs damage or HP for new accounts, fading out after initial kills. | Original Gears of War (retrospective by Lee Perry) | Perry cited ~90% churn for 0-kill first-match players in Gears 1 (anecdotal, no controlled A/B published). Violates competitive integrity if discovered. | **Negative** (refuse) |
| Loadout and combat assistance | Deathstreaks / comeback combat buffs | Grants extra HP, explosive drops, or second-chance down-states after consecutive deaths. | Call of Duty MW2 (2009) and MW3 (2011): Painkiller, Martyrdom, Final Stand | Universally banned in competitive rulesets (MLG) and removed from later CoD titles due to backlash. | **Negative** (refuse) |
| Loadout and combat assistance | Recommended starter class / loadout | Defaults new players to forgiving, versatile weapons (e.g., Assault Rifle / Triggerman) rather than high-skill glass cannons. | KrunkNative (default class 0 Triggerman), CoD default classes, Overwatch starter heroes | Reduces early frustration from picking niche weapons without altering combat math. | **Weak / Unpublished** (zero integrity cost, keep) |
| Coaching hints | Post-death / intermission contextual tips and killcam | Shows damage breakdown, killer position, or short optional tips (e.g., slidehop timing) after death. | CS2 (damage given/taken), Valorant (combat report), Dota 2, Overwatch (killcam) | Helps players diagnose why they died without changing rules; retention lift is unquantified in public studies. | **Weak / Unpublished** (safe, opt-out UI feature) |
| Tutorial gating | Mandatory interactive tutorial before PvP | Forces new players through a scripted range or bot course before multiplayer unlocks. | Valorant (short range), Apex Legends (Training + Orientation) | Teaches core inputs in client-download games, but adds friction and drop-off in instant-play browser FPS games. | **Weak / Unpublished** (refuse mandatory wall in browser FPS; keep optional) |
| Progression | Short-horizon session milestones and XP | Rewards match completion, damage, assists, and objectives (in addition to wins) with XP/cosmetics. | Almost all live-service FPS titles | Softens loss frustration while keeping combat 100% fair; exact retention delta varies by economy design. | **Weak / Unpublished** (standard, integrity-safe) |

---

## 2. The Evidence, With Sources

Public, controlled numerical evidence in competitive FPS adaptiveness is narrower than industry folklore suggests. Below is what is actually documented, with exact citations and honest markings where evidence is weak or offline-only.

### 2.1 Strong live or empirical evidence

1. **Skill-based lobby grouping protects retention and lowers quit rates (Activision, July 2024)**
   - Source: Activision Research, *Call of Duty Matchmaking Series #2: The Role of Skill in Matchmaking* (July 2024), `https://www.activision.com/cdn/research/CallofDuty_Matchmaking_Series_2.pdf`.
   - Method: Controlled 50/50 A/B test ("Deprioritize Skill Test") across North American *Call of Duty: Modern Warfare III* players in early 2024, secretly loosening skill constraints for 50% of players while holding the other 50% on standard SBMM.
   - Measured result: Loosening skill constraints dropped the 14-day returning player rate for **90% of players** (low-to-mid skill) and increased mid-match quit rates for **80% of players**. Only the **top 10%** highest-skilled players returned at a higher rate. Aggregate population retention dropped, and Activision documented the shrinkage feedback loop (as casuals leave, mid-tier players become the new bottom tier).
   - Takeaway for KrunkNative: Purely random lobbies without skill separation will bleed new and casual players. Ping and time-to-match stay top priority, with skill as the primary grouping guard.

2. **Individual performance + tenure + quit tendency beat win/loss alone for rating accuracy (Microsoft Research, March 2018)**
   - Source: Tom Minka, Ryan Cleven, Yordan Zaykov, *TrueSkill 2: An improved Bayesian skill rating system* (March 2018), `https://www.microsoft.com/en-us/research/publication/trueskill-2-an-improved-bayesian-skill-rating-system/`.
   - Method: Benchmarked on historical *Halo 5* multiplayer match telemetry.
   - Measured result: Match-outcome prediction accuracy rose from **52%** (original TrueSkill, win/loss only) to **68%** (TrueSkill 2, incorporating individual kill counts, experience/tenure, party membership, quit tendency, and cross-mode correlation).
   - Takeaway for KrunkNative: In 8-player FFA and 4v4 modes with drop-in/drop-out browser sessions, combining match outcome with capped individual performance (K/D and damage rate) converges much faster than win/loss alone, especially for detecting smurfs in matches 1-3.

3. **Uncertainty-tracked ratings (`RD` + volatility) stabilize matchmaking across activity gaps (Glickman, 2012/2022; Valve, April 2023)**
   - Source: Mark E. Glickman, *Example of the Glicko-2 system*, `http://www.glicko.net/glicko/glicko2.pdf`; Valve *Dota 2* Patch 7.33 "New Frontiers" (April 2023), `https://www.dota2.com/newfrontiers`.
   - Method: Mathematical specification (Glickman) and full production migration from fixed +/-25 Elo to Glicko Rank + Rank Confidence in Dota 2 (2023).
   - Measured result: No public retention percentage published by Valve, but Glicko-2's `RD` mathematically solves the two core browser-FPS rating problems: fast initial placement for fresh accounts (`RD = 350`) and re-calibration after inactivity without destabilizing daily regulars (`RD -> 50`).

### 2.2 Moderate, offline, or non-PvP evidence (do not over-extrapolate)

4. **Engagement-Optimized Matchmaking (EOMM) offline simulation (EA / UCLA, April 2017)**
   - Source: Zhengxing Chen et al., *EOMM: An Engagement Optimized Matchmaking Framework*, WWW 2017, `https://arxiv.org/abs/1702.06820` (`https://doi.org/10.1145/3038912.3052559`).
   - Method: Offline graph-matching simulation on historical data from an unnamed EA PvP game (pools of 200-500 players).
   - Measured result: Retained **0.3% to 1.1% more players per round** than pure SkillMM, compounding to **~15%** over 20 rounds in simulation, mainly by breaking consecutive loss streaks (L-L-L) where empirical churn probability spiked.
   - Honest caveat: This is an offline simulation, not a live competitive FPS A/B test, and it ignores long-term trust erosion when players detect streak rigging.

5. **Single-player / progression DDA (EA, April 2017) and Co-op AI Director (Valve, 2009)**
   - Sources: Su Xue et al., *Dynamic Difficulty Adjustment for Maximized Engagement in Digital Games*, WWW '17 Companion (`https://doi.org/10.1145/3041021.3054170`); Michael Booth, *The AI Systems of Left 4 Dead*, AIIDE / Valve (2009), `https://steamcdn-a.akamaihd.net/apps/valve/2009/ai_systems_of_l4d_mike_booth.pdf`.
   - Honest caveat: Xue et al. studied level-progression / match-3 difficulty spikes (no universal PvP FPS retention %); Booth's AI Director operates in PvE co-op where players want dramatic pacing against monsters. Neither justifies mid-match difficulty shifts in competitive PvP.

### 2.3 Weak, unpublished, or anecdotal evidence (explicitly marked)

- **Gears of War 0-kill churn anecdote**: Former Epic Games lead designer Lee Perry stated in interviews that roughly 9 out of 10 first-time *Gears of War* players who failed to get a kill in match 1 never queued a second match, motivating a temporary hidden damage boost. **Status: single-studio retrospective anecdote, no published dataset or controlled A/B test.** The churn insight (0-kill first matches are lethal to retention) is plausible and worth testing in KrunkNative telemetry, but the hidden damage boost cure is unacceptable in modern PvP.
- **Fortnite bot lobbies and Apex Legends Orientation Matches**: Both shipped at massive scale to protect new accounts (Apex requires 1 win or 3 top-5 finishes to graduate), **but neither Epic Games nor Respawn has published controlled retention-lift numbers.** Treat the onboarding concept as a strong hypothesis to validate with our own A/B test (Experiment P1).
- **Overwatch 2 role-delta and wide-group matchmaking** (`https://overwatch.blizzard.com/en-us/news/`): Blizzard published operational match-delta distributions and queue-time charts (Morgan Maddren dev blogs, 2023-2024), not retention lift percentages.
- **Coaching hints, beginner map pools, and killcams**: Widely used across CS2, Valorant, and Overwatch, **but public controlled A/B retention numbers do not exist.**

---

## 3. The What Feels Bad List

In competitive shooters, players tolerate losing when the rules feel consistent and transparent. They quit and warn others away when they suspect the server is putting a thumb on the scale.

1. **Mid-match difficulty changes and visible rubber banding**
   - *What players notice*: A bot that missed half its shots in minute 1 suddenly locks on and 3-taps players in minute 3 after the player builds a lead, or turns passive when the player falls behind.
   - *Why it breaks trust*: It invalidates player skill and map control. Even the *suspicion* of mid-match DDA ("scripting") triggered the *Zajonc v. Electronic Arts Inc.* class-action lawsuit (Nov 2020 to Mar 2021; dismissed only after EA showed engineering proof DDA was absent from Ultimate Team). In KrunkNative, bot parameters must be frozen for the entire 240 s match.

2. **Hidden combat assistance, damage scaling, or comeback crutches**
   - *What players notice*: Inconsistent time-to-kill (TTK) with the same weapon (e.g., KrunkNative Assault Rifle deals 23 body / 34.5 head damage; Sniper deals 100 body / 150 head), shots missing on-target or landing off-target depending on streak, or deathstreaks like *MW2/MW3* Painkiller / Martyrdom / Final Stand.
   - *Why it breaks trust*: Competitive gunplay relies on muscle-memory shot counting. Rewarding failure or altering damage/hitreg turns a deserved win into a loss and drives away core veterans (every CoD deathstreak was banned in MLG and eventually removed from the franchise).

3. **Obvious spawn protection and revenge spawns**
   - *What players notice*: Shooting a newly spawned opponent in the head for 0 damage because of an invulnerability timer, or winning a duel only for the killed player to spawn 2 seconds later directly behind them.
   - *Why it breaks trust*: Invulnerability shields punish aggressive map control; revenge spawns turn good positioning into random back-stabs. Fix bad spawns with LoS-excluded spawn scoring, not combat immunity.

4. **Throwing a brand-new player against a veteran or pro**
   - *What players notice*: Dying within 3 seconds of every spawn to a slidehopping veteran moving at > 110 u/s while still learning WASD and ADS.
   - *Why it breaks trust*: Produces 0-kill blowouts and immediate tab-close in a browser FPS. Activision's July 2024 A/B test proved that loosening skill constraints spikes mid-match quits for 80% of players and drops 14-day returns for 90%.

5. **Scoreboard and bot-identity manipulation**
   - *What players notice*: Bots disguised with fake human pings or fake clan tags while moving with robotic `imperfection_rate = 0.000` (like current `native_autobhop` at `33.4 ms` jump error), or fake rank badges hiding EOMM manipulation.
   - *Why it breaks trust*: Once players spot a disguised bot doing inhuman frame-0 hops, they assume the whole lobby is fake and lose respect for the leaderboard. Keep bot movement inside human imperfection bands (`0.03` to `0.10` provisional until human telemetry lands) and do not fabricate fake telemetry on the scoreboard.

6. **Mid-fight bot-quota thrashing**
   - *What players notice*: A bot popping out of existence mid-gunfight when a human connects, or a new bot spawning at a different difficulty tier mid-round.
   - *Why it breaks trust*: Breaks kill credit and continuity. `bot_quota_grace` (`10 s`) and dead-state-only removal (`remove_on_death`) should govern replacements, and any newly backfilled bot must inherit the lobby's frozen match tier.

7. **Unskippable tutorial walls in a browser FPS**
   - *What players notice*: Clicking `https://rust.krunk.io/` expecting instant action and hitting a 3-minute mandatory single-player shooting range.
   - *Why it breaks trust / hurts retention*: Browser FPS players have near-zero onboarding patience. Use live Orientation matches (instant spawn, real maps, low-tier bots) instead of a tutorial wall.

---

## 4. Specific Recommendation for KrunkNative

### 4.1 Current baseline on `https://rust.krunk.io/`

- Infrastructure: 47 concurrent lobbies on edge `172.16.5.10`, 47 official map JSONs, 38 modes (10 harness-ready active, 28 blocked), 240 s default rounds (`30 Hz` tick, `20 Hz` send), `max_players = 8` (FFA or 4v4), `bot_quota = 8`, `bot_quota_grace = 10`, `bot_difficulty = normal` (`1.0f`).
- Clamped C11 knobs in `/home/dev/src/KrunkNative/shared/src/bots.c` (`bot_apply_config`, lines 594-597) and `/home/dev/src/KrunkNative/shared/include/bots.h` (lines 35-38):
  - `difficulty`: clamped `[0.05, 3.0]` (`EASY = 0.65`, `NORMAL = 1.0`, `HARD = 1.8`, `MAX = 3.0`).
  - `accuracy`: clamped `[0.0, 100.0]`.
  - `target_distance`: clamped `[0.0, 5000.0]` (`NB_MAX_AWARENESS_DISTANCE`).
- Measured 720-episode harness spread (`skill_gap.json` + validation runs):
  - `simbots_casual_nn`: WR `23.3%` to `26.2%`, aim accuracy `31.4%`, K/D `0.29`.
  - `simbots_pro_nn`: WR `29.0%`, aim accuracy `31.8%`, K/D `0.35`.
  - `cs2_proxy_hard`: WR `33.5%` to `33.8%`, aim accuracy `63.9%`, K/D `0.82`.
  - `native_autobhop`: WR `67.9%`, aim accuracy `56.2%`, K/D `1.40`, `imperfection_rate = 0.000` (robotic).
  - `cs2_proxy_expert`: WR `78.3%` to `81.0%`, aim accuracy `73.8%`, K/D `2.18`.
- Target new-player challenge window: **35% to 55% match win rate** with a small positive skill delta.

### 4.2 Account skill estimate and window

Use **Glicko-2** (`mu`, `rd`, `sigma`) per account (and ephemeral cookie/session token for guest browser sessions), updated **strictly once per completed match** (never mid-match):

- **Initial values** (standard Glickman defaults): `mu_0 = 1500.0`, `rd_0 = 350.0`, `sigma_0 = 0.06`, system constant `tau = 0.5`.
- **Effective window**: Glicko-2's `rd` decays toward a floor `rd_min = 50.0` over ~15-20 completed matches (roughly 60-80 minutes of play at 4 min/match) and drifts back upward during inactivity (`rd_new = min(350, sqrt(rd^2 + c^2 * days_inactive))` with `c = 35`, reaching `350` after ~100 inactive days). This gives a natural 10-20 match recency window without hard cliff cutoffs.
- **Performance supplement (TrueSkill 2 principle)**: In 8-player FFA or 4v4 lobbies, compute a match score `s_total in [0, 1]` as:
  `s_total = (1 - alpha_perf) * s_placement + alpha_perf * clamp(0.5 + 0.25 * z_perf, 0.0, 1.0)`
  where `s_placement` is normalized lobby finish (`1.0` for 1st, `0.0` for last; or `1.0/0.5/0.0` for team win/draw/loss), `z_perf` is the player's standardized `(K/D + damage_per_min)` composite relative to the lobby mean, and `alpha_perf = 0.30` while `rd > 150` (fast calibration / smurf detection) tapering to `alpha_perf = 0.15` once `rd <= 150`.
- **Honest calibration note**: The `alpha_perf` weights (`0.30` / `0.15`) and `c = 35` inactivity constant are defensible starting priors; exact values must be validated against live `rust.krunk.io` match-outcome prediction accuracy after 14 days of telemetry.

### 4.3 Brand-new account (zero history or fresh guest session)

- **Zero mandatory tutorial wall**: Drop the player straight into an **Orientation Bracket** lobby on their first click (sub-10-second time to first shot).
- **Orientation Bracket rules**:
  - Active for matches `1..=3` (minimum 1 completed match).
  - Populated with **Tier 0** bots (`difficulty = 0.65`, `accuracy = 30.0`, `target_distance = 1200.0`, `slide_hop = 0`, squad coordination OFF) plus other Orientation humans (`matches <= 3` and `rd >= 250`).
  - **Early graduation (anti-smurf)**: Exit Orientation immediately *after* any completed match where the player either wins (1st in FFA or team win with K/D >= 1.0) OR records `K/D >= 1.5` with `kills >= 6`. If `K/D >= 2.5` with `kills >= 10` in match 1, jump directly to Tier 2 (`mu` seeded at `1650`, `rd = 220`) for match 2.
  - **Beginner map-pool bias**: For Orientation lobbies only, weight map selection toward clean, medium-cover maps with reliable spawns (`burg`, `sandstorm`, `littletown`, `subzero`, `undergrowth`, `freight`) and exclude chaotic/extreme-sightline maps (`shipyard`, `kanji`, `candy_heist`).

### 4.4 Four-tier clamped bot ladder and squad coordination lever

Never use `BOT_DIFFICULTY_MAX` (`3.0f`, `accuracy = 100.0`, `target_distance = 5000.0`) in public matchmaking. Hard-cap live matchmaking bot `accuracy <= 70.0` so bots never feel like aimbots. Use the upcoming **squad coordination layer** (per-role behavior, 3 s trade kills, crossfires, objective rotations) to separate Tier 2 and Tier 3.

| Bot Tier | Account `mu` band | `difficulty` | `accuracy` | `target_distance` | Movement (`slide_hop` / imp. band) | Squad coordination layer | Intended role |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| **Tier 0 (Orientation)** | `< 1300` or Orientation | `0.65` | `30.0` | `1200.0` | `slide_hop = 0` (walk, `simbots_casual_nn` pace) | OFF (independent) | New-player onboarding; targets 35-55% WR for beginners |
| **Tier 1 (Casual)** | `1300` to `1549` | `1.00` | `45.0` | `1200.0` | `slide_hop = 0` (light strafe, `imperfection 0.15-0.30`) | Minimal (basic objective awareness, no coordinated trades) | Everyday casual lobbies (replaces current flat `normal`) |
| **Tier 2 (Competent)** | `1550` to `1799` | `1.45` | `58.0` | `1600.0` | `slide_hop = 1` (human band `0.03-0.10`, never `0.000`) | ON: role assignment + objective rotation + 2-bot buddy trades | Skilled regulars; feels tactical rather than aimbotty |
| **Tier 3 (Veteran)** | `>= 1800` | `1.80` | `68.0` (cap `70.0`) | `1800.0` | `slide_hop = 1` (human band `0.03-0.10`) | FULL: roles, focus-fire calls, 3 s trade kills, coordinated site/hill holds | High-skill lobbies; hard without aimbot snaps |

- **Min and max bot tier relative to player**:
  - Floor: `max(0, player_tier - 1)` (veterans never get fed Tier 0 bots).
  - Ceiling: `min(3, player_tier + 1)` (beginners never face Tier 2-3 bots; Orientation accounts are strictly capped at Tier 0).
  - **Lobby tier selection**: When a match starts (`match_tick == 0`), compute the lobby bot tier from the **median `mu`** of connected humans (or `min` tier if any Orientation player is present in an Orientation lobby) and freeze that tier until `match_end`.
- **Honest calibration note**: The exact `accuracy` steps (`30 / 45 / 58 / 68`) and `mu` boundaries (`1300 / 1550 / 1800`) are initial engineering targets anchored to our measured proxy spread (`31.4%` casual to `73.8%` expert). Exact `accuracy` values for Tier 0 must be tuned in Experiment L1 and Experiment P1 so real beginners land squarely inside the 35-55% WR window.

### 4.5 Widening the lobby vs changing the bots

**Policy: Widen human matchmaking first (within hard safety caps), backfill with tier-frozen bots second, and NEVER change bot difficulty mid-match.**

Because KrunkNative is a browser FPS with 47 concurrent lobbies on `172.16.5.10`, players expect instant play (under 15 s) and lobbies already stay populated via `bot_quota 8` and `bot_quota_grace 10`:

| Queue elapsed time | Human skill band (`|mu_p - mu_lobby|`) | Ping delta cap | Action |
| --- | --- | --- | --- |
| `0 - 5 s` | `<= 150` | `<= 40 ms` | Match into existing lobby in exact tier band. |
| `5 - 10 s` | `<= 300` | `<= 60 ms` | Widen human band by +/-1 adjacent tier. |
| `10 - 15 s` | `<= 500` (HARD WALL: Orientation players NEVER widen into `mu >= 1650`) | `<= 80 ms` | Widen to nearest non-veteran lobby, or route Orientation player to a fresh Tier 0 bot-backfilled lobby at `t = 10 s`. |
| `>= 15 s` | n/a | Best edge | Open or join a bot-backfilled lobby (`bot_quota 8`) locked to the player's own tier. |

- **Intermission rebalance**: Between consecutive 240 s matches in the same lobby, re-compute team splits (for team modes like `tdm`, `point`, `sdm`) using current human `mu` values and re-evaluate the next match's bot tier from the updated human median `mu`. Never alter bots during active play.
- **Honest calibration note**: The `5 s / 10 s / 15 s` steps and `150 / 300 / 500` Glicko deltas should be measured against live hourly concurrency on `172.16.5.10` (peak vs off-peak) in Experiment P2.

### 4.6 What to build vs what to refuse

- **Build**:
  1. Between-match Glicko-2 `(mu, rd, sigma)` with capped performance supplement (`alpha_perf = 0.30 -> 0.15`).
  2. Orientation Bracket (matches 1-3, Tier 0 bots, early smurf graduation, beginner map weights, zero tutorial wall).
  3. Four-tier clamped bot ladder (`accuracy <= 70.0`) using squad coordination for Tiers 2-3 and human movement imperfection (`0.03-0.10`).
  4. Time-stepped matchmaking widening (`5s / 10s / 15s`) with hard Orientation protection and intermission team balancing.
  5. LoS-excluded weighted spawn scoring across the 47 official maps + optional opt-out post-death tip UI.
- **Refuse**:
  1. Any mid-match bot difficulty, accuracy, or policy change (rubber banding).
  2. Any hidden damage, health, speed, spread, or aim-assist handicap for struggling or new players.
  3. EOMM streak-rigging (deliberately feeding easy or hard lobbies based on W/L streak history).
  4. Scoreboard deception (fake bot pings, hidden bot status on robotic bots, fake rank badges).
  5. Mandatory unskippable tutorials or combat invulnerability shields on spawn.

---

## 5. The Experiment Plan

Split into experiments answerable locally in our 720-episode harness (`krunkbots-harness`, `90.09 eps/s`, ~8 s per 720-episode run) and experiments that require live player traffic on `https://rust.krunk.io/`.

### 5.1 Local Harness Experiments (runnable offline today / upon squad layer landing)

| ID | Question | Setup (720-episode suite) | Primary metrics & pass bar | Runtime |
| --- | --- | --- | --- | --- |
| **L1: Tier Ladder Monotonicity** | Do Tiers 0-3 produce clean, non-overlapping WR separation and place a beginner proxy inside the 35-55% WR target? | 720 side-swapped episodes (6 maps: 3 train `burg,sandstorm,littletown` + 3 held-out `subzero,undergrowth,freight`; seeds `101,202,303,404`; 1800 ticks at 30 Hz) across Tiers 0-3 vs `simbots_casual_nn`, `cs2_proxy_hard`, and `cs2_proxy_expert`. | Strict WR monotonicity `WR(T0) < WR(T1) < WR(T2) < WR(T3)` with non-overlapping 95% Wilson CIs; beginner proxy WR in `[0.35, 0.55]` vs Tier 0; held-out WR drop `<= 8 pp`. | < 2 min local |
| **L2: Squad Coord vs Aimbot Ablation** | Does `accuracy = 68 + squad_coord ON` match the challenge of `accuracy = 85 + squad_coord OFF` with fairer TTK and higher trade rate? | 720 episodes in NvN (4v4) team harness (`tdm`, `point`, `sdm`) once squad coordination layer lands; paired side-swapped comparison. | Equivalent team WR (within +/-5 pp), `trade_rate` significantly higher (`p < 0.01`, `cohens_dz >= 0.50`), and lower instant-snap deaths (`time_to_first_death_s` higher by >= 15%). | ~5 min local (pending NvN harness) |
| **L3: Anti-Rubber-Band Invariance** | Are bot and human combat parameters 100% invariant within a match under extreme blowouts and join/leave churn? | Deterministic server/harness integration test (Section 6.2) across 20 seeds with injected 0-15 blowouts, 5-death streaks, and mid-match joins/leaves. | 0 parameter mutations across all 7,200 ticks (240 s) per match; 0 damage/HP deviations for human slots. | < 10 s in CI |
| **L4: Spawn LoS Safety Audit** | Which of the 47 official maps have spawn points exposed to enemy LoS or < 2 s spawn-kills? | Static raycast + 720-episode spawn-survival sweep across all 47 map JSONs comparing current spawn selection vs LoS-excluded weighted scoring. | Spawn-kill rate (`life_s < 2.0`) reduced by >= 50%; zero spawns with direct enemy eye-height LoS when a safe node exists. | < 5 min local |

### 5.2 Live Site Experiments (`https://rust.krunk.io/`, 47 lobbies on `172.16.5.10`)

Randomize by account/session ID (50/50 split) so a player never flips treatments mid-session.

| ID | Question | Control vs Treatment | Primary metrics | Minimum run length & sample |
| --- | --- | --- | --- | --- |
| **P1: Orientation Bracket** | Does a 3-match Tier 0 Orientation Bracket with fast smurf graduation improve new-player retention? | Control: current uniform `bot_difficulty normal` across all 47 lobbies. Treatment: Tier 0 Orientation (matches 1-3, early exit on win or K/D >= 1.5). | Match-1 -> Match-2 continuation rate, 0-kill match-1 rate, mid-match quit rate, 7-day return rate, new-player WR (target 35-55%). | 14 days (target >= 1,000 new sessions per arm; ~80% power for a 5 pp lift on baseline ~40% continuation). |
| **P2: Glicko-2 Tiering + Widening** | Does between-match Glicko-2 tiering with `5s / 10s / 15s` widening cut quit rates without hurting queue time? | Control: current flat lobbies. Treatment: 4-tier bot ladder + Glicko-2 + widening schedule + intermission rebalance. | Mid-match quit rate, matches per session, 7-day return rate, p95 queue wait time (guardrail: `<= 15 s`), Glicko-2 outcome prediction accuracy. | 14-21 days across peak and off-peak hours on `172.16.5.10`. |
| **P3: Beginner Map Weighting** | Does biasing Orientation matches toward clean-cover maps (`burg`, `sandstorm`, `littletown`) improve early survival? | Control: uniform map pool in Orientation. Treatment: 6-map beginner pool for matches 1-3. | Median `time_to_first_death_s`, Match-1 -> Match-2 continuation rate. | 14 days (can run factorial with P1). |
| **P4: Opt-Out Post-Death Tips** | Do brief contextual tips (e.g., slidehop timing, weapon range) on the death screen improve skill growth and retention? | Control: standard death screen. Treatment: single-line contextual tip + permanent mute toggle. | Match-1 -> Match-5 retention, bhop speed adoption (`top_speed_ups`), opt-out rate (guardrail: `< 20%`). | 14 days. |

---

## 6. The Anti-Rubber-Band Rule (Enforceable Specification)

### 6.1 Normative Rule Wording

> **Rule ARB-1 (Match-Freeze Invariant)**: Once a match enters active play (`match_tick == 0`), the bot difficulty configuration (`difficulty`, `accuracy`, `target_distance`, `dmg_mlt`, `speed_mlt`, `range_mlt`, `spread_mlt`, `health_mlt`, `slide_hop`, `squad_coord_level`, and neural policy checkpoint ID) for every bot slot in that lobby is immutable until `match_end` (`240 s` or score limit). Mid-match score differentials, kill streaks, death streaks, remaining time, and human join/leave events MUST NOT modify any bot difficulty parameter. Any bot backfilled mid-match via `bot_quota` MUST inherit the lobby's frozen `match_tick == 0` configuration.
>
> **Rule ARB-2 (Between-Match Time Constant)**: Account skill estimates (`mu`, `rd`, `sigma`) and lobby bot-tier assignments MAY update ONLY across match boundaries (minimum interval: 1 completed match, nominal `240 s`). For non-Orientation accounts, a lobby's or account's assigned bot tier MUST NOT change by more than `1` tier step between consecutive matches. Fast smurf graduation out of Orientation Tier 0 (allowed up to Tier 2 when `K/D >= 2.5` and `kills >= 10`) STILL executes strictly between matches.
>
> **Rule ARB-3 (Zero Hidden Combat Handicaps)**: For every human player in a public match, combat multipliers (`dmg_mlt`, `health_mlt`, `speed_mlt`, `spread_mlt`), hitbox dimensions, and hit-registration tolerances MUST equal the mode's exact constant baseline (`1.0` in standard modes) independent of account age, `mu`, K/D, or consecutive deaths.

### 6.2 Automated Verification Test

Implement as a deterministic CI test in `krunkbots` / `KrunkNative` (`test_anti_rubber_band_invariants`):

```text
TEST test_anti_rubber_band_invariants:
  1. Setup a lobby in mode=0 (ffa) and mode=1 (tdm) on map=burg with seed=101,
     bot_quota=8, initial lobby_tier=1 (difficulty=1.0, accuracy=45.0, target_distance=1200.0).
  2. At match_tick == 0, record canonical BotConfigSnapshot S_0 for every bot slot:
     {difficulty, accuracy, target_distance, dmg_mlt, speed_mlt, range_mlt,
      spread_mlt, health_mlt, slide_hop, squad_coord_level, policy_id}.
  3. Run full 7,200-tick match (240 s at 30 Hz) while injecting adversarial events:
     - Tick 600: force human score blowout (human=15, bots=0).
     - Tick 1800: force human 6-death streak (human=0, bots=15).
     - Tick 3000: connect a high-mu veteran human (mu=2200) and trigger bot_quota_victim.
     - Tick 4200: disconnect the veteran human and let bot_quota_tick respawn a replacement bot.
     - Tick 5400: trigger 10-second remaining endgame window.
  4. On EVERY tick k in 1..=7200:
     - ASSERT every active bot slot's BotConfigSnapshot == S_0 (bitwise float equality).
     - ASSERT any newly spawned backfill bot's BotConfigSnapshot == S_0.
  5. Human combat invariance check (ARB-3):
     - Spawn 3 human profiles: (new_account, mu=1500, death_streak=6),
       (mid_account, mu=1500, death_streak=0), (vet_account, mu=2200, kill_streak=10).
     - Fire 1 body shot and 1 headshot per weapon (Sniper, AR, SMG, Revolver) at fixed target.
     - ASSERT damage dealt is identical across all 3 profiles and equals default_weapon_table() exact values.
  6. Between-match time constant check (ARB-2):
     - Simulate 20 consecutive matches for a calibrated account (rd <= 150) alternating 20-0 wins and 0-20 losses.
     - ASSERT |tier(m + 1) - tier(m)| <= 1 for all m in 0..19.
     - ASSERT zero calls to update_account_glicko2() occur while match_state == PLAYING.
```

---

## 7. Sources

All claims in this document trace to the following sources (checked 2026-12-24):

1. Activision Research, *Call of Duty Matchmaking Series #2: The Role of Skill in Matchmaking* (July 2024): `https://www.activision.com/cdn/research/CallofDuty_Matchmaking_Series_2.pdf`
2. Tom Minka, Ryan Cleven, Yordan Zaykov (Microsoft Research), *TrueSkill 2: An improved Bayesian skill rating system* (March 2018): `https://www.microsoft.com/en-us/research/publication/trueskill-2-an-improved-bayesian-skill-rating-system/`
3. Zhengxing Chen et al. (EA / UCLA), *EOMM: An Engagement Optimized Matchmaking Framework*, WWW 2017 (April 2017): `https://arxiv.org/abs/1702.06820` and `https://doi.org/10.1145/3038912.3052559`
4. Su Xue et al. (EA), *Dynamic Difficulty Adjustment for Maximized Engagement in Digital Games*, WWW '17 Companion (April 2017): `https://doi.org/10.1145/3041021.3054170`
5. Mark E. Glickman, *Example of the Glicko-2 system* (2012 / 2022): `http://www.glicko.net/glicko/glicko2.pdf`
6. Valve Corporation, *Dota 2: The New Frontiers Update (Patch 7.33, Glicko matchmaking)* (April 2023): `https://www.dota2.com/newfrontiers`
7. Michael Booth (Valve Software), *The AI Systems of Left 4 Dead*, AIIDE / Stanford (2009): `https://steamcdn-a.akamaihd.net/apps/valve/2009/ai_systems_of_l4d_mike_booth.pdf`
8. Blizzard Entertainment, *Overwatch 2* Matchmaking Developer Blogs (Morgan Maddren / Director's Take, 2023-2024): `https://overwatch.blizzard.com/en-us/news/`
9. *Zajonc v. Electronic Arts Inc.*, N.D. Cal. (filed November 2020, voluntarily dismissed March 2021): public court docket summary via Justia / GamesIndustry.biz (DDA "scripting" backlash case).
10. Internal KrunkNative / krunkbots measurements (2026-12-24): `/home/dev/src/krunkbots/docs/skill_gap.json`, `/home/dev/src/krunkbots/docs/metrics_spec.md`, `/home/dev/src/krunkbots/docs/modes_matrix.json`, `/home/dev/src/krunkbots/docs/game_study.md`, `/home/dev/src/KrunkNative/shared/src/bots.c`, `/home/dev/src/KrunkNative/shared/include/bots.h`.
