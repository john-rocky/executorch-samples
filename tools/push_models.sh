#!/bin/bash
# Puts both builds of all four models on the device, and the engine switch with them.
#
#   tools/push_models.sh coreml [device-udid]
#   tools/push_models.sh cpu    [device-udid]
#
# Both engines' files go over every time. Only one is read per launch, but a missing file does not
# stop the reel — the act just says so and shows nothing — so a half-populated device produces a
# recording that looks like a run and is missing an act.
set -euo pipefail

ENGINE="${1:?coreml or cpu}"
DEVICE="${2:?give your device id (xcrun devicectl list devices)}"
BUNDLE=com.daisukemajima.etshowreel
PTE="${PTE:-$HOME/code/executorch-convert/pte}"

MODELS=(depth_anything_v2_small modnet_portrait_matting pidnet_s_cityscapes yolox_s)

missing=0
for m in "${MODELS[@]}"; do
  for v in coreml_all xnnpack_fp32; do
    [ -f "$PTE/${m}_${v}.pte" ] || { echo "missing: ${m}_${v}.pte"; missing=1; }
  done
done
[ "$missing" -eq 0 ] || { echo "build them first: python convert/export_<model>.py"; exit 1; }

put() {
  xcrun devicectl device copy to --device "$DEVICE" --domain-type appDataContainer \
    --domain-identifier "$BUNDLE" --source "$1" --destination "Documents/$2" >/dev/null
}

for m in "${MODELS[@]}"; do
  for v in coreml_all xnnpack_fp32; do
    echo "  ${m}_${v}.pte"
    put "$PTE/${m}_${v}.pte" "${m}_${v}.pte"
  done
done

echo "$ENGINE" > /tmp/engine.txt
put /tmp/engine.txt engine.txt
echo "engine.txt = $ENGINE"
