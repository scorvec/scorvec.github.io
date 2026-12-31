#!/usr/bin/env bash
# The verification database: every 00Z run's matched pairs, every model, kept for good in the monthly releases
# verify-db-YYYY-MM of this repository: against the surface stations (sfc_<init>.parquet), the radiosondes (raob_)
# and Stage IV (rain_), the pairs' sums that windows of runs are scored from (stats_, stn_) and their gauge pairs
# (gauge_), all by scripts/verify/mverify_scores.py; the ensembles' (ens-sfc-<m>_, ens-raob-<m>_, ens-rain-<m>_,
# ens-stats_, ens-stn_, ens-rel_, ens-gauge_) by ens_verify.py; every model's 500 hPa height (z500-<m>_, ens-z500-<m>_,
# ens-z500m-<m>_<init>.npz), ERA5's (era5-z500_<day>.npz, filed under the month of the day), each run's anomaly
# correlations (acc_<init>.parquet) and the ensembles' and ERA5's sea-level pressure (ens-msl-<m>_, era5-msl_) by
# scripts/verify/z500_acc.py, in releases of their own, verify-z500-YYYY-MM (a month of every kind would pass GitHub's
# 1000 files a release); every single run's upper air on nine levels and above 50 hPa (upa-, ups-<m>_<init>.npz) and ERA5's
# (era5-upa_<day>.npz) by scripts/verify/upper_fields.py, the radiosondes' (raob-upa_<day>.npz) by balloons.py, and what airliners measured each day (acobs_<day>.npz) with
# those runs' errors against it (acstat_<day>.parquet) by scripts/verify/aircraft.py, in releases verify-upper-YYYY-MM; the days 1-35 runs' weekly
# anomalies (wk-gefs_, wk-geps_, wk-aifs-subs_<init>.npz) and ERA5's samples (wk-era5_<YYYYMM>.npz) by scripts/verify/weeks_acc.py,
# in yearly releases verify-weeks-YYYY; every atmospheric-river run's coast (ar-det-<m>_, ar-ens-<m>_<init>.npz) and
# ERA5's (era5-ar_<day>.npz) by scripts/ar/ar_track.py, in releases verify-ar-YYYY-MM; every warm-conveyor-belt run's
# counts (wcb-ens-ifs_<init>.npz) and ERA5's belts (era5-wcb_<day>.npz) by scripts/wcb/wcb_track.py, and every
# ensemble run's strong cyclone tracks (storm-ens-<m>_<init>.npz) and ERA5's (era5-storm_<day>.npz) by
# scripts/ensmaps/storm_track.py, in releases verify-track-YYYY-MM; IMERG's days on the common grid
# (imerg_<day>.npz) and every ensemble run's global rain sums against them (ens-grain-<m>_<init>.npz) by
# scripts/verify/ens_rain_global.py, in releases verify-rain-YYYY-MM; every single run's cloud cover and precipitation type
# (sky-<m>_<init>.npz), the satellites' cloud (goes-cloud_<day>.npz) and the airports' weather (airport-type_<day>.parquet) by
# scripts/verify/sky.py, in releases verify-sky-YYYY-MM; the single models' 06, 12 and 18Z runs, matched as
# the 00Z ones (cyc-sfc_, cyc-raob_, cyc-rain_, cyc-stats_<init>.parquet), in releases verify-cyc-YYYY-MM. A second copy is kept in the
# site's object store, under verify-db/YYYY-MM/ (the month in the file's name). No file is ever deleted in either place.
# One that has to be made again (observations that came late, a model field read wrongly) keeps its first version beside
# it as <kind>_<init>.v1.parquet, which nothing here reads (revise), and is itself in <the month's release>-revised, as is
# whatever a month's full release has no room for.
#
#   verifydb.sh list                 every file the database holds, one name per line
#   verifydb.sh fetch KIND N DIR     the newest N runs' KIND_<init> files (N 'all': every run) into DIR
#   verifydb.sh get DIR NAME...      the named files into DIR
#   verifydb.sh upload DIR           DIR's files into their months' releases (made when missing), but none it holds
#   verifydb.sh revise DIR           DIR's files in the place of the ones it holds, each first version kept as .v1; a file
#                                    already revised is left as it is, one it does not hold is added
#   verifydb.sh mirror               every file the object store lacks into it, checked against GitHub's SHA-256
#
# Needs gh with GH_TOKEN and GITHUB_REPOSITORY (as in Actions); mirror, the FRAMES_S3_* store settings as well.
# VERIFYDB_RESERVE (default 400): the requests of the hour's API allowance every command leaves to the other workflows.
set -euo pipefail
R=${GITHUB_REPOSITORY:?}

# every file of the database as "TAG NAME SIZE DIGEST ID", in the release it belongs in (tag_of: a 500 hPa file filed in a
# verify-db- release before they had their own is not counted, so it is fetched again into its own). One paginated
# request for all the releases with their files: a request per release, in every job of a backfill, spent the API's
# hourly allowance (403 "API rate limit exceeded"). Ten releases a page: a page of a hundred carries every file's record
# (16 MB) and GitHub's answer timed out (HTTP 504).
assets() {
  gh_wait gh api --paginate "repos/$R/releases?per_page=10" \
    -q '.[] | select(.tag_name | test("^verify-(db|cyc|z500|upper|weeks|ar|track|rain|sky)-")) | .tag_name as $t | .assets[] | "\($t) \(.name) \(.size) \(.digest) \(.id)"' |
    awk '{ d = substr($2, index($2, "_") + 1); f = ($2 ~ /^(z500-|ens-z500|era5-z500_|acc_|ens-msl-|era5-msl_)/) ? "verify-z500" : "verify-db"
           f = ($2 ~ /^(upa-|era5-upa_|raob-upa_|ups-|era5-ups_|acobs_|acstat_)/) ? "verify-upper" : f
           f = ($2 ~ /^(ar-|era5-ar_)/) ? "verify-ar" : f
           f = ($2 ~ /^(wcb-|era5-wcb_|storm-|era5-storm_)/) ? "verify-track" : f
           f = ($2 ~ /^(ens-grain-|imerg_)/) ? "verify-rain" : f
           f = ($2 ~ /^(sky-|goes-cloud_|metar-type_|airport-type_)/) ? "verify-sky" : f
           f = ($2 ~ /^cyc-/) ? "verify-cyc" : f
           f = ($2 ~ /^wk-/) ? "verify-weeks-" substr(d, 1, 4) : f "-" substr(d, 1, 4) "-" substr(d, 5, 2)
           if ($1 == f || $1 == f "-revised") print }'
}
# the API's hourly allowance is the repository's, shared by every workflow: a batch of files (a backfill's uploads, two
# requests each) waits for its reset rather than spend the last VERIFYDB_RESERVE requests the site's deploys and the
# other jobs need. Asking for the allowance is not counted against it.
reserve() {
  local left reset wait
  read -r left reset <<< "$(gh api rate_limit -q '.resources.core | "\(.remaining) \(.reset)"' 2>/dev/null || true)"
  [[ $left =~ ^[0-9]+$ && $reset =~ ^[0-9]+$ ]] && (( left < ${VERIFYDB_RESERVE:-400} )) || return 0
  wait=$(( reset - $(date +%s) + 30 ))
  (( wait > 0 )) || return 0
  echo "::warning::GitHub's API allowance is down to $left requests: waiting $wait s for its reset" >&2
  sleep "$wait"
}
# a gh command, again after the API's hourly allowance resets when it answers "rate limit", or a minute or two later
# when GitHub answers with a server error (HTTP 5xx: "We couldn't respond to your request in time"); a few tries
gh_wait() {
  local k out
  for k in 1 2 3; do
    reserve
    if out=$("$@" 2>&1); then [ -z "$out" ] || echo "$out"; return 0; fi
    echo "$out" >&2
    if grep -qE "HTTP 5[0-9]{2}" <<< "$out"; then
      echo "::warning::GitHub answered with a server error: again in $(( 60 * k )) s (try $k)" >&2
      sleep $(( 60 * k ))
      continue
    fi
    grep -qi "rate limit" <<< "$out" || return 1
    local reset; reset=$(gh api rate_limit -q .resources.core.reset 2>/dev/null || echo $(( $(date +%s) + 600 )))
    echo "::warning::GitHub's API allowance is spent: waiting $(( reset - $(date +%s) + 30 )) s (try $k)" >&2
    sleep $(( reset - $(date +%s) > 0 ? reset - $(date +%s) + 30 : 30 ))
  done
  return 1
}
# the release a file belongs in: the 500 hPa and sea-level pressure kinds in verify-z500-, the upper-air fields in
# verify-upper-, the atmospheric rivers' in verify-ar-, the warm conveyor belts' and the cyclones' in verify-track-,
# the global rain against IMERG in verify-rain-, the 06, 12 and 18Z runs' pairs in verify-cyc-, the rest in verify-db-, by the month in its name;
# the weekly kinds in verify-weeks-, by its year
tag_of() {
  local d=${1#*_} p=verify-db
  [[ $1 == wk-* ]] && { echo "verify-weeks-${d:0:4}"; return; }
  [[ $1 =~ ^(z500-|ens-z500|era5-z500_|acc_|ens-msl-|era5-msl_) ]] && p=verify-z500
  [[ $1 =~ ^(upa-|era5-upa_|raob-upa_|ups-|era5-ups_|acobs_|acstat_) ]] && p=verify-upper
  [[ $1 =~ ^(ar-|era5-ar_) ]] && p=verify-ar
  [[ $1 =~ ^(wcb-|era5-wcb_|storm-|era5-storm_) ]] && p=verify-track
  [[ $1 =~ ^(ens-grain-|imerg_) ]] && p=verify-rain
  [[ $1 =~ ^(sky-|goes-cloud_|metar-type_|airport-type_) ]] && p=verify-sky
  [[ $1 == cyc-* ]] && p=verify-cyc
  echo "$p-${d:0:4}-${d:4:2}"
}
# NAME... as "TAG -p NAME -p NAME ...", one line per release: the one HELD (assets' lines) has the file in, else its month's
by_tag() {
  { sed 's/^/held /' <<< "$HELD"; for n in "$@"; do echo "want $n $(tag_of "$n")"; done; } |
    awk '$1 == "held" { at[$3] = $2; next } { t = ($2 in at) ? at[$2] : $3; p[t] = p[t] " -p " $2 } END { for (t in p) print t p[t] }'
}

case "${1:-}" in
  list)
    assets | cut -d' ' -f2 | sort
    ;;
  fetch)
    kind=${2:?KIND}; n=${3:?N}; dir=${4:?DIR}; mkdir -p "$dir"
    HELD=$(assets)
    names=$(cut -d' ' -f2 <<< "$HELD" | sort | grep -E "^${kind}_[0-9]{10}\.(parquet|npz)$" || true)
    [ "$n" = all ] || names=$(tail -n "$n" <<< "$names")
    # one download per release, its files named
    # shellcheck disable=SC2086  # the names are meant to split
    [ -z "$names" ] || by_tag $names | while read -r tag pats; do
      # shellcheck disable=SC2086  # the -p arguments are meant to split
      gh_wait gh release download "$tag" -R "$R" -D "$dir" --clobber $pats
    done
    echo "database: $(find "$dir" -name "${kind}_*" | wc -l) ${kind} files"
    ;;
  get)
    dir=${2:?DIR}; shift 2; mkdir -p "$dir"
    HELD=$(assets)
    # one download per release, its files named
    by_tag "$@" | while read -r tag pats; do
      # shellcheck disable=SC2086  # the -p arguments are meant to split
      gh_wait gh release download "$tag" -R "$R" -D "$dir" --clobber $pats
    done
    ;;
  upload | revise)
    # VERIFYDB_PACE (seconds, optional): a pause after each file, for a batch of many (a backfill's ERA5 days)
    dir=${2:?DIR}
    files=$(find "$dir" -maxdepth 1 \( -name '*_*.parquet' -o -name '*_*.npz' \) | sort)
    [ -n "$files" ] || exit 0
    ids=$(assets | awk '{ print $1 "/" $2, $5 }')   # what the database holds, with GitHub's number for each file
    held=$(cut -d' ' -f1 <<< "$ids")
    for tag in $(for f in $files; do tag_of "$(basename "$f")"; done | sort -u); do
      month=${tag: -7}
      if [[ $tag == verify-weeks-* ]]; then
        title="Weekly verification database ${tag: -4}"
        notes="The days 1-35 ensembles' weekly-mean anomalies against 1991-2020 and their truth (scripts/verify/weeks_acc.py), on the WMO 1.5 degree grid: wk-gefs_<init>.npz (GEFS, Monday and Thursday 00Z: the weeks' anomalies before the drift correction and the daily zonal means it is estimated from), wk-geps_<init>.npz (GEPS, the page's weekly maps), wk-aifs-subs_<init>.npz (AIFS-SUBS, every 00Z run, the page's weekly maps) and wk-era5_<YYYYMM>.npz (ERA5 at 00Z and 12Z of each day of the month, int16 as gefs_daily.pack). 2 m temperature, 500 hPa height and sea-level pressure; verification.html scores them."
      elif [[ $tag == verify-ar-* ]]; then
        title="Atmospheric rivers database $month"
        notes="Every atmospheric-river run's coast (scripts/ar/ar_track.py): ar-det-<m>_<init>.npz (AIFS, IFS control, GFS, GDPS at 00Z and 12Z, 6-hourly to day 7) and ar-ens-<m>_<init>.npz (AIFS-ENS, IFS-ENS, GEFS, GEPS, every member, to day 15): IVT 1000-300 hPa at the 11 coastal points and along the coastal transect, and whether each is in a detected river (scripts/ar/ardetect.py, within a cell of its 0.5-degree grid); era5-ar_<day>.npz, ERA5 at 00, 06, 12 and 18Z the same way, with its IVT components and rivers on the detection grid. ar.html scores them."
      elif [[ $tag == verify-cyc-* ]]; then
        title="Verification database $month, 06, 12 and 18Z"
        notes="The 06, 12 and 18Z runs of the month matched with the observations as the 00Z ones of verify-db-$month are (scripts/verify/mverify_scores.py): cyc-sfc_<init>.parquet against surface stations (GHCNh), cyc-raob_ against radiosondes (IGRA2), cyc-rain_ 24 h totals against Stage IV, one row per pair, and cyc-stats_, the pairs' sums. GFS, IFS control and AIFS, and GDPS at 12Z; the 06 and 18Z runs at the steps that end at 00 and 12Z, IFS's to day 6."
      elif [[ $tag == verify-rain-* ]]; then
        title="Global rain database $month"
        notes="The ensembles' 24 h rain over the globe against NASA's IMERG (scripts/verify/ens_rain_global.py): imerg_<day>.npz (GPM IMERG Late daily, 00Z to 00Z, averaged onto the 0.5 degree common grid between 60S and 60N, mm) and ens-grain-<m>_<init>.npz (IFS-ENS, AIFS-ENS, GEFS and GEPS at 00Z, days 1-15: area-weighted sums per region and day of the fair CRPS, the ensemble mean's error and the members' variance, rank histograms and reliability counts per threshold, and per 1 degree cell and lead group the mean, the analysis and the CRPS). verification.html scores them."
      elif [[ $tag == verify-track-* ]]; then
        title="Warm conveyor belts and cyclones database $month"
        notes="Every warm-conveyor-belt run (scripts/wcb/wcb_track.py): wcb-ens-ifs_<init>.npz (IFS-ENS 00Z, 12-hourly to 168 h), per lead and stage (inflow, ascent, outflow) how many of the members identified had the stage over each 1 degree column, from the ELIAS 2.0 networks (scripts/wcb/elias.py); era5-wcb_<day>.npz, ERA5 at 00Z through the same networks, each stage's columns (bit-packed); storm-ens-<m>_<init>.npz (IFS-ENS, AIFS-ENS, GEFS, GEPS at 00Z and 12Z), every member's strong cyclone tracks from scripts/ensmaps/ensmaps_cyclones.py, centre by centre (member, step, lat, lon, hPa); era5-storm_<day>.npz, ERA5's strong centres on the day through the same tracker and the points within 300 km of one (bit-packed, 0.5 degree). circulation.html and ens-anomalies.html score them."
      elif [[ $tag == verify-upper-* ]]; then
        title="Upper-air fields database $month"
        notes="Every single run's upper air (scripts/verify/upper_fields.py) on the WMO 1.5 degree grid: upa-<m>_<init>.npz (GFS, IFS control, AIFS, GDPS at 00Z; height, temperature and wind at 925-50 hPa, specific humidity at 925-300 hPa; the analysis and days 1, 3, 5, 7 and 10) and era5-upa_<day>.npz (ERA5 at 00Z), with ups-<m>_<init>.npz and era5-ups_<day>.npz the same above 50 hPa (70 to 1 hPa, the levels each model publishes), 16-bit integers at fixed steps (upper_fields.PACK); raob-upa_<day>.npz, the 00Z radiosondes of NOAA's IGRA2 at 925-10 hPa and where each balloon was (scripts/verify/balloons.py); acobs_<day>.npz, the wind and temperature airliners measured within half an hour of 00Z (NOAA MADIS), averaged in boxes of 1.5 degrees and 1,000 ft, and acstat_<day>.parquet, the runs' errors against them (scripts/verify/aircraft.py). verification.html maps their errors."
      elif [[ $tag == verify-sky-* ]]; then
        title="Cloud cover and precipitation type database $month"
        notes="Every single run's sky (scripts/verify/sky.py): sky-<m>_<init>.npz (GFS, IFS control, AIFS, GDPS at 00Z, days 1, 3, 5, 7 and 10: total cloud cover in percent on the WMO 1.5 degree grid, and the type of precipitation at 20-72N on the model's own grid), goes-cloud_<day>.npz (the cloud cover GOES-19 and GOES-18 see at 00Z, from NOAA's 2 km cloud mask) and airport-type_<day>.parquet (what fell at each airport at 00Z, from all its reports around it and their remarks, NOAA's public MADIS archive; metar-type_<day>.parquet: from the nearest report alone)."
      elif [[ $tag == verify-z500-* ]]; then
        title="500 hPa height database $month"
        notes="Every model's 500 hPa height (scripts/verify/z500_acc.py) on the WMO 1.5 degree grid: z500-<m>_<init>.npz (deterministic, to day 10), ens-z500-<m>_ (ensemble mean) and ens-z500m-<m>_ (every member, 2.5 degree, 20-90N) to day 15, era5-z500_<day>.npz (ERA5 at 00Z), and acc_<init>.parquet, each run's anomaly correlations against ERA5; the ensembles' mean sea-level pressure ens-msl-<m>_<init>.npz and ERA5's era5-msl_<day>.npz (hPa, 2.5 degree, 20-90N), for the days 1-15 Arctic Oscillation."
      else
        title="Verification database $month"
        notes="Every 00Z run of the month matched with the observations, every model (scripts/verify/mverify_scores.py, mverify), one row per pair (mverify.match.PAIR_COLUMNS, and kept: whether mverify's default cuts keep it): sfc_<init>.parquet against surface stations (GHCNh), raob_<init>.parquet against radiosondes (IGRA2), rain_<init>.parquet 24 h totals against Stage IV on the 0.5 degree grid. stats_ and stn_ hold the pairs' sums that windows of runs are scored from, gauge_ the 24 h gauge pairs in those sums (the sums are made again without a total that fails quality control later, scripts/verify/gauge_qc.py). The ensembles (scripts/verify/ens_verify.py: IFS-ENS, AIFS-ENS, GEFS, GEPS to day 15) keep one row per case with its members summarised (mverify.ensemble.summarise): ens-sfc-<m>_, ens-raob-<m>_ and ens-rain-<m>_<init>.parquet, their sums ens-stats_ and ens-rel_ and the ensemble means' sums at each station ens-stn_, and the gauge cases in them ens-gauge_."
      fi
      if ! grep -q "^$tag/" <<< "$held" && ! gh release view "$tag" -R "$R" >/dev/null 2>&1; then
        # another job may make the same month's release at the same moment: a failed create is fine if it now exists
        gh_wait gh release create "$tag" -R "$R" --latest=false --title "$title" --notes "$notes" \
          || gh release view "$tag" -R "$R" >/dev/null
      fi
      for f in $files; do
        name=$(basename "$f")
        [ "$(tag_of "$name")" = "$tag" ] || continue
        # a file the database holds stays as it is: a run matched again later (a half-finished upload) may have lost a
        # model its source no longer keeps; only revise takes a file's place, and keeps the first version under .v1
        first=${name%.*}.v1.${name##*.} id= to=$tag
        if grep -qxF -e "$tag/$name" -e "$tag-revised/$name" <<< "$held"; then
          if [ "$1" = upload ] || grep -qxF "$tag/$first" <<< "$held" || ! grep -qxF "$tag/$name" <<< "$held"; then
            echo "database: $name already in $tag, kept"; continue
          fi
          id=$(awk -v f="$tag/$name" '$1 == f { print $2 }' <<< "$ids")
        fi
        # a release holds 1000 files at most: a second version, or a file its month has no room for, goes beside it
        if [ -n "$id" ] || (( $(grep -c "^$tag/" <<< "$held") > 950 )); then
          to=$tag-revised
          gh release view "$to" -R "$R" >/dev/null 2>&1 ||
            gh_wait gh release create "$to" -R "$R" --latest=false --title "$title, revised" \
              --notes "Files of $tag made again since (the first version of each is there, as <kind>_<init>.v1), and those it had no room for (scripts/verify/verifydb.sh)." ||
            gh release view "$to" -R "$R" >/dev/null
        fi
        [ -z "$id" ] || gh_wait gh api -X PATCH "repos/$R/releases/assets/$id" -f name="$first" --silent
        if ! gh_wait gh release upload "$to" "$f" -R "$R"; then   # no --clobber: never replaced
          # an upload cut off by the allowance may have landed: what the release holds now decides
          if ! gh release view "$to" -R "$R" --json assets -q '.assets[].name' | grep -qxF "$name"; then
            [ -z "$id" ] || gh_wait gh api -X PATCH "repos/$R/releases/assets/$id" -f name="$name" --silent   # as it was
            exit 1
          fi
        fi
        echo "database: $name in $to"
        sleep "${VERIFYDB_PACE:-0}"
      done
    done
    ;;
  mirror)
    LIB="$(cd "$(dirname "$0")/../lib" && pwd)"   # here only: the other commands run from a checkout of scripts/verify
    # shellcheck source=../lib/frames_env.sh
    . "$LIB/frames_env.sh"
    frames_store_ready || { echo "::error::the object store is not usable: the database's second copy is not made"; exit 1; }
    work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
    "$FRAMES_PY" "$LIB/frames_store.py" files verify-db > "$work/store.txt"
    # every kind of release in one folder a month (the month in the file's name), each file from the release it belongs
    # in (as list)
    HELD=$(assets)
    awk '{ d = substr($2, index($2, "_") + 1); print "verify-db/" substr(d, 1, 4) "-" substr(d, 5, 2) "/" $2, $3, $4 }' \
      <<< "$HELD" > "$work/github.txt"
    # the files the store lacks; one it holds at another size, or that GitHub no longer holds, is reported, not changed,
    # but for a revised one: that takes the place of its first version once the store has that under its own name (.v1)
    awk -v revised="$work/revised.txt" 'pass == 1 { if (NF == 2) s[$1] = $2; next }
      pass == 2 { all[$1] = $2; next }
      { g[$1] = 1; v = $1; sub(/\.[a-z]+$/, ".v1&", v) }
      !($1 in s) { print; next }
      s[$1] != $2 && (v in all) && s[$1] == all[v] { if ((v in s) && s[v] == all[v]) print > revised; else later++; next }
      s[$1] != $2 { printf "::warning::%s: %s bytes in the object store, %s on GitHub\n", $1, s[$1], $2 > "/dev/stderr" }
      END { for (k in s) if (!(k in g)) printf "::warning::%s: in the object store only, not on GitHub\n", k > "/dev/stderr"
            if (later) print later " revised files wait for the next pass: their first versions are copied in this one" > "/dev/stderr" }' \
      pass=1 "$work/store.txt" pass=2 "$work/github.txt" pass=3 "$work/github.txt" > "$work/want.txt"
    touch "$work/revised.txt"
    copy() {   # LIST [--no-replace]: the listed files, a month at a time, each checked against GitHub's SHA-256
      for m in $(cut -d/ -f2 "$1" | sort -u); do
        grep "^verify-db/$m/" "$1" > "$work/month.txt"
        mkdir -p "$work/verify-db/$m"
        # shellcheck disable=SC2046  # the names are meant to split
        by_tag $(awk -F'[/ ]' '{ print $3 }' "$work/month.txt") | while read -r tag pats; do
          # shellcheck disable=SC2086  # the -p arguments are meant to split
          gh_wait gh release download "$tag" -R "$R" -D "$work/verify-db/$m" $pats
        done
        awk -F'[/ ]' '{ sub(/^sha256:/, "", $5); print $5 "  " $3 }' "$work/month.txt" > "$work/sums.txt"
        (cd "$work/verify-db/$m" && sha256sum --quiet -c "$work/sums.txt")
        "$FRAMES_PY" "$LIB/frames_store.py" sync ${2:+"$2"} --root "$work" "+verify-db/$m"
        rm -rf "${work:?}/verify-db/$m"
      done
    }
    copy "$work/want.txt" --no-replace
    copy "$work/revised.txt"
    echo "database: $(wc -l < "$work/github.txt") files on GitHub, $(wc -l < "$work/want.txt") of them copied to the object store now, $(wc -l < "$work/revised.txt") revised ones"
    ;;
  *)
    sed -n '/^#   verifydb.sh/,/^set/p' "$0" | sed '$d'; exit 2
    ;;
esac
