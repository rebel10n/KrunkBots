use crate::{LeaderboardRow, PairwiseCell};
use serde::Deserialize;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct SkillGapFile {
    pub modes: Vec<SkillGapMode>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SkillGapMode {
    pub mode_id: u64,
    pub mode_key: String,
    pub name: String,
    pub status: String,
    #[serde(default)]
    pub targets: Vec<SkillGapTarget>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SkillGapTarget {
    pub id: String,
    pub metric: String,
    #[allow(dead_code)]
    pub op: String,
    #[serde(default)]
    pub value: Option<f64>,
    #[serde(default)]
    pub low: Option<f64>,
    #[serde(default)]
    pub high: Option<f64>,
    #[serde(default)]
    pub reference_agent: Option<String>,
    #[serde(default)]
    pub max_t_p_two_sided: Option<f64>,
    #[serde(default)]
    pub max_sign_p_two_sided: Option<f64>,
    #[serde(default)]
    pub min_cohens_dz: Option<f64>,
    #[serde(default = "default_true")]
    pub required: bool,
}

fn default_true() -> bool {
    true
}

const UNMEASURED_DIMENSIONS: &[&str] = &[
    "trade_rate",
    "objective_contribution",
];

fn lookup_paired_kill_diff<'a>(
    pairwise: &'a [PairwiseCell],
    agent: &str,
    ref_agent: &str,
) -> Option<(bool, &'a PairwiseCell)> {
    for cell in pairwise {
        if cell.agent_a == agent && cell.agent_b == ref_agent {
            return Some((false, cell));
        }
        if cell.agent_b == agent && cell.agent_a == ref_agent {
            return Some((true, cell));
        }
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateOutcome {
    Pass,
    Fail,
    BlockedNonActive,
}

pub fn evaluate_and_print(
    skill_gap_path: &Path,
    selected_mode: Option<&str>,
    leaderboard: &[LeaderboardRow],
    pairwise: &[PairwiseCell],
) -> Result<GateOutcome, String> {
    let raw = fs::read_to_string(skill_gap_path)
        .map_err(|e| format!("failed to read skill gap file {}: {e}", skill_gap_path.display()))?;
    let parsed: SkillGapFile = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid JSON in skill gap file {}: {e}", skill_gap_path.display()))?;

    let qlow = selected_mode.unwrap_or("ffa").to_ascii_lowercase();
    let mode_entry = parsed
        .modes
        .iter()
        .find(|m| {
            m.mode_id.to_string() == qlow
                || m.mode_key.to_ascii_lowercase() == qlow
                || m.name.to_ascii_lowercase() == qlow
        })
        .ok_or_else(|| {
            format!(
                "mode '{qlow}' not found in skill gap file {}",
                skill_gap_path.display()
            )
        })?;

    println!();
    println!(
        "## Skill Gap Gate (`{}:{}` - status: `{}`)",
        mode_entry.mode_id, mode_entry.mode_key, mode_entry.status
    );
    println!();

    if mode_entry.status != "active" || mode_entry.targets.is_empty() {
        println!(
            "No active skill-gap targets for mode `{}:{}` (status: `{}`).",
            mode_entry.mode_id, mode_entry.mode_key, mode_entry.status
        );
        println!();
        println!("Skill gap gate verdict: BLOCKED_NON_ACTIVE (non-active mode or zero targets cannot pass).");
        return Ok(GateOutcome::BlockedNonActive);
    }

    // Validate required target fields upfront so even an empty leaderboard cannot silently pass.
    for target in &mode_entry.targets {
        if target.metric == "kill_diff_paired" {
            if target
                .reference_agent
                .as_deref()
                .map(|s| s.trim().is_empty())
                .unwrap_or(true)
            {
                return Err(format!(
                    "kill_diff_paired target '{}' is missing required field 'reference_agent'",
                    target.id
                ));
            }
        }
    }

    if leaderboard.is_empty() {
        println!("No agents evaluated (leaderboard is empty).");
        println!();
        println!("Skill gap gate verdict: FAIL (empty leaderboard cannot pass).");
        return Ok(GateOutcome::Fail);
    }

    println!("| Agent | Target | Req | Status | Measured | Threshold | Confidence |");
    println!("| --- | --- | --- | --- | --- | --- | --- |");

    let mut any_required_failed = false;

    for row in leaderboard {
        for target in &mode_entry.targets {
            let (status, measured_s, thresh_s, conf_s) = match target.metric.as_str() {
                "win_rate_wilson.ci95_low" => {
                    let w = &row.intervals.win_rate_wilson;
                    let thr = target.value.unwrap_or(0.0);
                    let ok = w.ci95_low >= thr;
                    (
                        ok,
                        format!("{:.3}", w.ci95_low),
                        format!("ci95_low >= {:.3}", thr),
                        format!(
                            "WR={:.1}% [95% Wilson {:.3}, {:.3}] n={}",
                            w.rate * 100.0,
                            w.ci95_low,
                            w.ci95_high,
                            w.n
                        ),
                    )
                }
                "kd_ratio.mean" | "kd_ratio.ci95_low" => {
                    let m = &row.intervals.kd_ratio;
                    let thr = target.value.unwrap_or(0.0);
                    let ok = m.ci95_low >= thr;
                    (
                        ok,
                        format!("ci95_low={:.3} (mean={:.3})", m.ci95_low, m.mean),
                        format!("ci95_low >= {:.3}", thr),
                        format!("95% CI [{:.3}, {:.3}] n={}", m.ci95_low, m.ci95_high, m.n),
                    )
                }
                "damage_per_round.mean" | "damage_per_round.ci95_low" => {
                    let m = &row.intervals.damage_per_round;
                    let thr = target.value.unwrap_or(0.0);
                    let ok = m.ci95_low >= thr;
                    (
                        ok,
                        format!("ci95_low={:.1} (mean={:.1})", m.ci95_low, m.mean),
                        format!("ci95_low >= {:.1}", thr),
                        format!("95% CI [{:.1}, {:.1}] n={}", m.ci95_low, m.ci95_high, m.n),
                    )
                }
                "top_speed_ups.mean" | "top_speed_ups.ci95_low" => {
                    let m = &row.intervals.top_speed_ups;
                    let thr = target.value.unwrap_or(0.0);
                    let ok = m.ci95_low >= thr;
                    (
                        ok,
                        format!("ci95_low={:.1} (mean={:.1})", m.ci95_low, m.mean),
                        format!("ci95_low >= {:.1}", thr),
                        format!("95% CI [{:.1}, {:.1}] n={}", m.ci95_low, m.ci95_high, m.n),
                    )
                }
                "imperfection_rate.mean" => {
                    let m = &row.intervals.imperfection_rate;
                    let lo = target.low.unwrap_or(0.03);
                    let hi = target.high.unwrap_or(0.10);
                    let ok = m.mean >= lo && m.mean <= hi;
                    (
                        ok,
                        format!("{:.3}", m.mean),
                        format!("[{:.2}, {:.2}]", lo, hi),
                        format!("95% CI [{:.3}, {:.3}] PROV", m.ci95_low, m.ci95_high),
                    )
                }
                "aim_accuracy" | "aim_accuracy.mean" | "aim_accuracy.ci95_low" => {
                    let m = &row.intervals.aim_accuracy;
                    if let Some(thr) = target.value {
                        let ok = m.ci95_low >= thr;
                        (
                            ok,
                            format!("ci95_low={:.3} (mean={:.3})", m.ci95_low, m.mean),
                            format!("ci95_low >= {:.3}", thr),
                            format!("95% CI [{:.3}, {:.3}] n={}", m.ci95_low, m.ci95_high, m.n),
                        )
                    } else {
                        println!(
                            "| `{}` | `{}` | {} | `MEASURED` | {:.1}% | informational | 95% CI [{:.1}%, {:.1}%] n={} |",
                            row.agent,
                            target.id,
                            if target.required { "yes" } else { "no" },
                            m.mean * 100.0,
                            m.ci95_low * 100.0,
                            m.ci95_high * 100.0,
                            m.n
                        );
                        continue;
                    }
                }
                "time_to_first_contact_s" | "time_to_first_contact_s.mean" => {
                    let m = &row.intervals.time_to_first_contact_s;
                    if let Some(thr) = target.value {
                        let ok = m.ci95_high <= thr;
                        (
                            ok,
                            format!("ci95_high={:.2}s (mean={:.2}s)", m.ci95_high, m.mean),
                            format!("ci95_high <= {:.2}s", thr),
                            format!("95% CI [{:.2}s, {:.2}s] n={}", m.ci95_low, m.ci95_high, m.n),
                        )
                    } else {
                        println!(
                            "| `{}` | `{}` | {} | `MEASURED` | {:.2}s | informational | 95% CI [{:.2}s, {:.2}s] n={} |",
                            row.agent,
                            target.id,
                            if target.required { "yes" } else { "no" },
                            m.mean,
                            m.ci95_low,
                            m.ci95_high,
                            m.n
                        );
                        continue;
                    }
                }
                "damage_per_engagement" | "damage_per_engagement.mean" => {
                    let m = &row.intervals.damage_per_engagement;
                    if let Some(thr) = target.value {
                        let ok = m.ci95_low >= thr;
                        (
                            ok,
                            format!("ci95_low={:.1} (mean={:.1})", m.ci95_low, m.mean),
                            format!("ci95_low >= {:.1}", thr),
                            format!("95% CI [{:.1}, {:.1}] n={}", m.ci95_low, m.ci95_high, m.n),
                        )
                    } else {
                        println!(
                            "| `{}` | `{}` | {} | `MEASURED` | {:.1} | informational | 95% CI [{:.1}, {:.1}] n={} |",
                            row.agent,
                            target.id,
                            if target.required { "yes" } else { "no" },
                            m.mean,
                            m.ci95_low,
                            m.ci95_high,
                            m.n
                        );
                        continue;
                    }
                }
                "kill_diff_paired" => {
                    let Some(ref_ag) = target.reference_agent.as_deref().filter(|s| !s.trim().is_empty()) else {
                        return Err(format!(
                            "kill_diff_paired target '{}' is missing required field 'reference_agent'",
                            target.id
                        ));
                    };
                    if row.agent == ref_ag {
                        println!(
                            "| `{}` | `{}` | {} | `SKIP` | self | vs `{}` | n/a |",
                            row.agent,
                            target.id,
                            if target.required { "yes" } else { "no" },
                            ref_ag
                        );
                        continue;
                    }
                    let Some((flipped, cell)) = lookup_paired_kill_diff(pairwise, &row.agent, ref_ag) else {
                        let tag = if target.required {
                            any_required_failed = true;
                            "FAIL"
                        } else {
                            "SKIP"
                        };
                        println!(
                            "| `{}` | `{}` | {} | `{}` | missing pair | vs `{}` | include `{}` in --agents |",
                            row.agent,
                            target.id,
                            if target.required { "yes" } else { "no" },
                            tag,
                            ref_ag,
                            ref_ag
                        );
                        continue;
                    };
                    let pt = &cell.kill_diff_paired;
                    let mean_diff = if flipped { -pt.mean_diff } else { pt.mean_diff };
                    let dz = if flipped { -pt.cohens_dz } else { pt.cohens_dz };
                    let max_tp = target.max_t_p_two_sided.unwrap_or(0.01);
                    let max_sp = target.max_sign_p_two_sided.unwrap_or(0.01);
                    let min_dz = target.min_cohens_dz.unwrap_or(0.50);
                    let ok = mean_diff > 0.0
                        && pt.t_p_two_sided < max_tp
                        && pt.sign_p_two_sided < max_sp
                        && dz >= min_dz;
                    (
                        ok,
                        format!("{:+.2} (dz={:+.2})", mean_diff, dz),
                        format!("t_p<{max_tp}, sign_p<{max_sp}, dz>={min_dz:.2}"),
                        format!(
                            "t_p={:.2e} sign_p={:.2e} n={}",
                            pt.t_p_two_sided, pt.sign_p_two_sided, pt.n_pairs
                        ),
                    )
                }
                other => {
                    let is_trade_1v1 = other == "trade_rate";
                    let is_unmeasured = UNMEASURED_DIMENSIONS.contains(&other);
                    let tag = if is_trade_1v1 {
                        if target.required {
                            any_required_failed = true;
                        }
                        "SKIP_NOT_DEFINED_1V1"
                    } else if is_unmeasured {
                        if target.required {
                            any_required_failed = true;
                        }
                        "UNMEASURED"
                    } else if target.required {
                        any_required_failed = true;
                        "FAIL"
                    } else {
                        "SKIP"
                    };
                    let label = if is_trade_1v1 {
                        "undefined in 1v1 (no teammates; needs >=2v2)".to_string()
                    } else if is_unmeasured {
                        format!("not instrumented: `{other}`")
                    } else {
                        format!("unknown metric `{other}`")
                    };
                    println!(
                        "| `{}` | `{}` | {} | `{}` | {} | blocked | n/a |",
                        row.agent,
                        target.id,
                        if target.required { "yes" } else { "no" },
                        tag,
                        label
                    );
                    continue;
                }
            };

            let tag = if status {
                "PASS"
            } else if target.required {
                any_required_failed = true;
                "FAIL"
            } else {
                "WARN"
            };
            println!(
                "| `{}` | `{}` | {} | `{}` | {} | {} | {} |",
                row.agent,
                target.id,
                if target.required { "yes" } else { "no" },
                tag,
                measured_s,
                thresh_s,
                conf_s
            );
        }
    }

    println!();
    if any_required_failed {
        println!("Skill gap gate verdict: FAIL (one or more required targets failed, skipped, or unmeasured).");
        Ok(GateOutcome::Fail)
    } else {
        println!("Skill gap gate verdict: PASS (all required targets passed).");
        Ok(GateOutcome::Pass)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_reference_agent_errors_instead_of_defaulting() {
        let tmp = std::env::temp_dir().join("krunkbots_skill_gap_missing_ref.json");
        let body = r#"{
          "modes": [{
            "mode_id": 0,
            "mode_key": "ffa",
            "name": "FFA",
            "status": "active",
            "targets": [{
              "id": "bad_pair",
              "metric": "kill_diff_paired",
              "op": "beats",
              "required": true
            }]
          }]
        }"#;
        fs::write(&tmp, body).unwrap();
        let res = evaluate_and_print(&tmp, Some("ffa"), &[], &[]);
        let _ = fs::remove_file(&tmp);
        assert!(res.is_err(), "expected error when reference_agent is missing");
    }

    #[test]
    fn empty_leaderboard_fails_instead_of_passing() {
        let tmp = std::env::temp_dir().join("krunkbots_skill_gap_empty_lb.json");
        let body = r#"{
          "modes": [{
            "mode_id": 0,
            "mode_key": "ffa",
            "name": "FFA",
            "status": "active",
            "targets": [{
              "id": "wr",
              "metric": "win_rate_wilson.ci95_low",
              "op": ">=",
              "value": 0.55,
              "required": true
            }]
          }]
        }"#;
        fs::write(&tmp, body).unwrap();
        let res = evaluate_and_print(&tmp, Some("ffa"), &[], &[]).unwrap();
        let _ = fs::remove_file(&tmp);
        assert_eq!(res, GateOutcome::Fail);
    }
}
