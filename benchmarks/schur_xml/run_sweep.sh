#!/bin/bash
# Sweep MueLu XML overrides for the BIPN pressure Schur AMG (variants.txt).
# Usage: run_sweep.sh local|slurm OUTPUT_DIR
#
# Environment:
#   SVMP_EXE        solver (default: build/svMultiPhysics-build/bin/svmultiphysics)
#   SVMP_CASES      fluid cases (default: "iliac"; "pipe" is the generated 1M-tet pipe)
#   SVMP_PIPE_CASE  generated pipe case (default: build/benchmarks/large-pipe/case)
#   SVMP_STEPS      time steps (default: 20 for iliac, 10 for pipe)
#   SVMP_RANKS      MPI ranks in local mode (default 1; slurm mode uses one GPU)
#   SVMP_VARIANTS   label subset (default: all)
#   SVMP_REPEAT     repeats per variant (default 1)
# Failed variants are listed in OUTPUT_DIR/failed.txt; the sweep continues.
set -uo pipefail

mode=${1:?usage: run_sweep.sh local|slurm OUTPUT_DIR}
out=${2:?usage: run_sweep.sh local|slurm OUTPUT_DIR}
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
exe=${SVMP_EXE:-$repo/build/svMultiPhysics-build/bin/svmultiphysics}
pipe_case=${SVMP_PIPE_CASE:-$repo/build/benchmarks/large-pipe/case}
[[ $mode == local || $mode == slurm ]] || { echo "mode must be local or slurm" >&2; exit 1; }
[[ -x $exe ]] || { echo "missing executable $exe" >&2; exit 1; }
[[ ! -e $out ]] || { echo "$out exists; choose a new output directory" >&2; exit 1; }
mkdir -p "$out"
cp -r "$here/variants.txt" "$here/configs" "$out/"
echo "$exe" > "$out/executable.txt"

launch=(--ranks "${SVMP_RANKS:-1}")
[[ $mode == slurm ]] && launch=(--launcher srun --srun-exact --cpu-bind cores
    --gpus-per-node 1 --gpus-per-task 1 --ranks 1)

for case in ${SVMP_CASES:-iliac}; do
  case_args=(); steps=${SVMP_STEPS:-20}
  [[ $case == pipe ]] && { case_args=(--case "$pipe_case"); steps=${SVMP_STEPS:-10}; }
  while read -r label config settings; do
    [[ -z $label || $label == \#* ]] && continue
    [[ -z ${SVMP_VARIANTS:-} || " $SVMP_VARIANTS " == *" $label "* ]] || continue
    xml_args=()
    [[ $config != - ]] && xml_args=(--schur-xml "$here/configs/$config.xml")
    echo "[$case] $label $config $settings"
    env $settings python3 "$repo/benchmarks/schur_amg/run_benchmark.py" --exe "$exe" \
      "${launch[@]}" ${case_args[@]+"${case_args[@]}"} ${xml_args[@]+"${xml_args[@]}"} \
      --preconditioner schur-amg --gmres-preconditioner resistance --assembly kokkos \
      --steps "$steps" --repeat "${SVMP_REPEAT:-1}" --stats \
      --output "$out/fluid/$case/$label" < /dev/null \
      || echo "$case/$label" >> "$out/failed.txt"
  done < "$here/variants.txt"
done

python3 "$repo/benchmarks/gpu_options/summarize.py" "$out" --reference-fluid baseline || true
echo "Results: $out"
