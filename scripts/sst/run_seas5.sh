#!/bin/bash
# ECMWF SEAS5 seasonal outlook driver — the steps of .github/workflows/seas5.yml.
#
# Rule (2026-10-04): downloads run in GitHub Actions only; never download anything twice. Three stages:
#
#   run_seas5.sh fetch  YYYYMM   this issue's monthly forecasts from the CDS — sequential, one key. Refused
#                                outside GitHub Actions (seas5_ref.guard_fetch). Exit 3 = issue not out yet.
#   run_seas5.sh fetch-sub YYYYMM  the products' own 6-hourly / daily forecast pulls, which the CDS can queue for
#                                hours each: stopped at SUB_DEADLINE (epoch seconds). A request left in the CDS queue
#                                is adopted by the next run; what is still owed is listed in $SEAS5_PENDING, and the
#                                build keeps the issue open (seas5_status.json) until the list is empty.
#   run_seas5.sh tables YYYYMM   derived hindcast tables for the issue's start month (seas5_ref.py). With
#                                TABLES_FETCH=1 (Actions only) a missing table's raw hindcast kind is fetched,
#                                reduced and deleted, one kind at a time, within BUDGET_MIN minutes; without it
#                                only what is already on disk is reduced. TABLES_QUICK=1: only the monthly product's
#                                hindcasts (minutes), so an issue's first run publishes the main charts at once.
#   run_seas5.sh build  YYYYMM   every product from this issue's forecasts + the derived tables, no network.
#                                Also an offline build helper: SEAS5_DATA=<dir with forecast/ and ref/>
#                                SST_SITE_ROOT=<scratch> SEAS5_OFFLINE=1 scripts/sst/run_seas5.sh build 202609
#
# Outputs: assets/sst/seas5_*.webp, assets/sst/data/seas5_*.json, and seas5_status.json (complete = every
# hindcast table of the start month exists, so later firings of the workflow are no-ops). Derived tables:
# $SEAS5_REF_DIR (default scripts/sst/data/seas5/ref), mirrored to the release seas5-ref-v1 by the workflow.
set -uo pipefail
cd "$(dirname "$0")" || exit 1
PY="${PYTHON:-python}"
export MPLBACKEND=Agg
CMD="${1:?usage: run_seas5.sh fetch|fetch-sub|fetch-l7|ssw|tables|build [YYYYMM]}"
ISSUE="${2:-$(date -u +%Y%m)}"
MM="${ISSUE:4:2}"
export SEAS5_ISSUE="$ISSUE"     # raw hindcast fetches take their lead-hour calendar from the issue year (leap Februaries)
SITE="${SST_SITE_ROOT:-$(cd ../.. && pwd)}"
PENDING_FILE="${SEAS5_PENDING:-${RUNNER_TEMP:-.}/seas5_pending_$ISSUE.txt}"
FAILED=()
PENDING=()
step() {   # step <label> <command...> — best-effort; a failed product never sinks the others
  local label="$1"; shift
  echo "::group::$label"
  if "$@"; then echo "::endgroup::"; else echo "::endgroup::"; echo "::warning::$label FAILED"; FAILED+=("$label"); fi
}
timed() {   # timed <label> <command...> — a step that ends at SUB_DEADLINE; not started or cut short = pending
  local label="$1" left=$(( ${SUB_DEADLINE:-0} - $(date +%s) )) rc; shift
  if [ "$left" -lt 30 ]; then echo "$label: no time left this run"; PENDING+=("$label"); return; fi
  local owed=0; [ -n "${CDS_SEQ_OWED:-}" ] && owed=$(wc -l < "$CDS_SEQ_OWED" 2>/dev/null || echo 0)
  echo "::group::$label"
  timeout --signal=INT --kill-after=60 "$left" "$@"; rc=$?
  echo "::endgroup::"
  if [ -n "${CDS_SEQ_OWED:-}" ] && [ "$(wc -l < "$CDS_SEQ_OWED" 2>/dev/null || echo 0)" -gt "$owed" ]; then
    echo "$label: not all here yet"; PENDING+=("$label")
  elif [ $rc -eq 124 ] || [ $rc -eq 137 ]; then echo "$label: still in the CDS queue — the next run continues"; PENDING+=("$label")
  elif [ $rc -ne 0 ]; then echo "::warning::$label FAILED"; FAILED+=("$label"); fi
}

case "$CMD" in
fetch)
  LOG=$(mktemp)
  "$PY" seas5_outlook.py fetch --issue "$ISSUE" 2>&1 | tee "$LOG"
  rc=${PIPESTATUS[0]}
  if grep -q "CHECK THE REQUEST" "$LOG"; then echo "::error::SEAS5 $ISSUE: MARS keeps rejecting the request - check it"; exit 1; fi
  if grep -q -e "is not on the CDS yet" -e "the CDS is busy" "$LOG"; then exit 3; fi   # 3 = try again later
  [ "$rc" -eq 0 ] || exit 1
  exit 0
  ;;
fetch-sub)
  # SEAS5_SUB=ahead (the machine that fetches the issue's daily and six-hourly forecasts): the CDS holds a few
  # requests of the key in its queue at once (cds_seq AHEAD_MAX), so a pass places the next ones and a pass awaits
  # those placed, in the order of the page's cards, until nothing is owed or SUB_DEADLINE has passed.
  # SEAS5_SUB=check (a run that gets those files from elsewhere): nothing is asked of the CDS, the pass only lists
  # what is still owed. Unset: each sequential.
  SUBS=("seas5_popT.py fetch" "seas5_extremes.py fetch" "seas5_wind.py fetch" "seas5_snow.py fetch"
        "seas5_regimes_fetch.py forecast" "seas5_ssw.py fetch --only u10")
  subs() { local s; for s in "${SUBS[@]}"; do "$PY" $s --issue "$ISSUE" || true; done; }   # $s: a script and its words
  export CDS_SEQ_OWED="${CDS_SEQ_OWED:-$(mktemp)}"
  case "${SEAS5_SUB:-}" in
  ahead)
    while :; do
      : > "$CDS_SEQ_OWED"; CDS_SEQ_AHEAD=queue subs | grep -e "job " -e "FAILED" -e "failed" || true
      [ -s "$CDS_SEQ_OWED" ] || break                                  # everything is here
      [ "$(date +%s)" -lt "${SUB_DEADLINE:-0}" ] || break
      T=$(date +%s); : > "$CDS_SEQ_OWED"; CDS_SEQ_AHEAD=collect subs | grep -e "done " -e "adopting" -e "failed" || true
      # a pass that had nothing to await (the queue is held by other requests) comes back in a quarter of an hour
      if [ $(( $(date +%s) - T )) -lt 600 ]; then sleep 900; else sleep 60; fi
    done
    export CDS_SEQ_AHEAD=check ;;   # the list of what is still owed, below, asks the CDS for nothing more
  check) export CDS_SEQ_AHEAD=check ;;
  esac
  timed "fetch popT (6-hourly t2m, US + Brazil)"      "$PY" seas5_popT.py fetch --issue "$ISSUE"
  timed "fetch extremes (daily Tmax/Tmin)"            "$PY" seas5_extremes.py fetch --issue "$ISSUE"
  timed "fetch wind (6-hourly 10 m u/v, US)"          "$PY" seas5_wind.py fetch --issue "$ISSUE"
  timed "fetch snowfall (daily, North America)"       "$PY" seas5_snow.py fetch --issue "$ISSUE"
  timed "fetch regimes (daily z500, 51 members)"      "$PY" seas5_regimes_fetch.py forecast --issue "$ISSUE"
  # the polar-vortex product (one small daily u10 request; its monthly u100 comes with fetch-l7) publishes on its own
  # (seas5.yml "Publish the polar-vortex product")
  timed "fetch polar vortex (daily u10)"              "$PY" seas5_ssw.py fetch --issue "$ISSUE" --only u10
  printf '%s\n' "${PENDING[@]:-}" | sed '/^$/d' > "$PENDING_FILE"
  [ ${#PENDING[@]} -eq 0 ] || echo "::notice::forecast fetches still owed: ${PENDING[*]}"
  [ ${#FAILED[@]} -eq 0 ] || echo "::warning::forecast fetches failed: ${FAILED[*]}"
  exit 0
  ;;
fetch-l7)
  # lead month 7 (from the October 2026 issue): the sub-daily product reduced to the monthly definition, in
  # seas5_lead7.COMBINED order (single-level requests first). Budgeted: the CDS queued pressure-level requests
  # 1.5–4.5 h each on 2026-10-07/08; no new request after the job has less than 120 min left (timeout 340 min),
  # and one still queued 30 min later is left on the CDS for the next run to adopt; the cache keeps what came.
  L7B=200; if [ -n "${JOB_T0:-}" ]; then L7B=$(( 340 - ( $(date +%s) - JOB_T0 ) / 60 - 120 )); fi
  "$PY" seas5_ssw.py fetch --issue "$ISSUE" --only u100 || echo "::warning::monthly u100 forecast not fetched (the vortex card shows 10 hPa only)"
  if [ "$L7B" -gt 0 ]; then
    timeout --signal=INT --kill-after=60 "$(( L7B + 30 ))m" \
      "$PY" seas5_lead7.py forecast --issue "$ISSUE" --budget-min "$L7B" || echo "::warning::lead-7 fields incomplete — the next run continues"
  else
    echo "::warning::no time left for the lead-7 fetch this run"
  fi
  exit 0
  ;;
ssw)
  "$PY" seas5_ssw.py build --issue "$ISSUE"
  exit $?
  ;;
tables)
  ARGS=(hindcast --month "$MM")
  if [ "${TABLES_FETCH:-0}" = "1" ]; then ARGS+=(--fetch --budget-min "${BUDGET_MIN:-200}"); fi
  if [ "${TABLES_QUICK:-0}" = "1" ]; then ARGS+=(--quick); fi
  "$PY" seas5_ref.py "${ARGS[@]}"
  "$PY" seas5_ref.py missing --month "$MM" >/dev/null
  exit $?
  ;;
build)
  step "outlook (indices, terciles, maps, polar caps)" "$PY" seas5_outlook.py build --issue "$ISSUE" --previous 3
  step "normals"                    "$PY" seas5_normals.py --issue "$ISSUE"
  step "teleconnections"            "$PY" seas5_tele.py --issue "$ISSUE"
  step "regimes"                    "$PY" seas5_regimes.py --issue "$ISSUE"      # after the outlook: quotes its DJF rel. Niño-3.4
  step "popT"                       "$PY" seas5_popT.py build --issue "$ISSUE"
  step "threshold days"             "$PY" seas5_extremes_build.py "$ISSUE"
  step "cold-snap runs"             "$PY" seas5_runs.py --issue "$ISSUE"
  step "wind events"                "$PY" seas5_wind.py build --issue "$ISSUE"
  step "snowfall"                   "$PY" seas5_snow.py build --issue "$ISSUE"
  step "polar vortex / SSW risk"    "$PY" seas5_ssw.py build --issue "$ISSUE"
  MISSING=$("$PY" seas5_ref.py missing --month "$MM")
  MISS7=$("$PY" seas5_lead7.py missing --issue "$ISSUE")
  OWED=""; [ -f "$PENDING_FILE" ] && OWED=$(paste -sd'|' "$PENDING_FILE")
  "$PY" - "$ISSUE" "$MISSING" "$(IFS='|'; echo "${FAILED[*]:-}")" "$SITE/assets/sst/data/seas5_status.json" "$MISS7" "$OWED" <<'EOF'
import json, sys, time
issue, missing, failed, out, miss7, owed = sys.argv[1:7]
failed = [f for f in failed.split("|") if f]
owed = [f for f in owed.split("|") if f]
# complete = the main outlook built, every hindcast table of the start month exists (the lead-7 tables included),
# every lead-7 forecast supplement was fetched and no forecast pull is still waiting in the CDS queue; a failed
# minor product does not hold the issue open (re-running would not fix it), it is listed for a human instead
doc = {"issue": issue, "generated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
       "missing_tables": missing.split(), "missing_lead7_forecast": miss7.split(), "pending_fetches": owed,
       "failed": failed,
       "complete": not missing.split() and not miss7.split() and not owed
       and not any(f.startswith("outlook") for f in failed)}
open(out, "w").write(json.dumps(doc, separators=(",", ":")))
print("status:", doc)
EOF
  [ ${#FAILED[@]} -eq 0 ] || { echo "failed products: ${FAILED[*]}"; }
  exit 0
  ;;
*) echo "unknown command $CMD" >&2; exit 2 ;;
esac
