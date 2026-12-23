#!/bin/bash
# Sets the phone up for the language-model comparison and runs one engine.
#
#   tools/llm_demo.sh push            # app, both builds, tokenizer, reel = llm
#   tools/llm_demo.sh coreml          # run on the Neural Engine
#   tools/llm_demo.sh cpu             # run on XNNPACK
#   tools/llm_demo.sh log             # what the last run measured
#
# Both .pte files hold the same weights. The Core ML one could not run at all before
# pytorch/executorch#21979; it needs no patched runtime, only an export that has the fix.
set -uo pipefail

D="${DEVICE:?set DEVICE to your device id (xcrun devicectl list devices)}"
B=com.daisukemajima.etshowreel
HERE="$(cd "$(dirname "$0")" && pwd)"
STAGE="${STAGE:-$HOME/Downloads/etllm}"

put() {
  xcrun devicectl device copy to --device "$D" --domain-type appDataContainer \
    --domain-identifier "$B" --source "$1" --destination "Documents/$2" >/dev/null 2>&1 \
    && echo "  $2"
}

case "${1:-}" in
push)
  mkdir -p "$STAGE"
  APP=$(find "$HERE/.." -name ETShowreel.app -path "*Release-iphoneos*" 2>/dev/null | head -1)
  [ -n "$APP" ] || { echo "build Release first"; exit 1; }
  xcrun devicectl device install app --device "$D" "$APP" >/dev/null && echo "  app"
  for f in lfm_coreml.pte lfm_xnnpack.pte lfm_tokenizer.json; do
    [ -f "$STAGE/$f" ] || { echo "missing $STAGE/$f"; exit 1; }
    put "$STAGE/$f" "$f"
  done
  printf 'llm' > /tmp/reel.txt && put /tmp/reel.txt reel.txt
  ;;
coreml|cpu)
  printf '%s' "$1" > /tmp/engine.txt && put /tmp/engine.txt engine.txt
  xcrun devicectl device process launch --device "$D" --terminate-existing "$B" >/dev/null \
    && echo "running on $1 — the first Core ML launch compiles the model, which takes minutes"
  ;;
log)
  xcrun devicectl device copy from --device "$D" --domain-type appDataContainer \
    --domain-identifier "$B" --source Documents/reel_log.txt --destination /tmp/reel_log.txt \
    >/dev/null 2>&1
  tail -12 /tmp/reel_log.txt
  ;;
*)
  sed -n '2,10p' "$0"; exit 1;;
esac
