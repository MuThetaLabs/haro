# Call with a trusted kit root, an unmodified power field, and a temperature field.
haro_check_linux() {
    [ "$#" -eq 3 ] || return 2
    for file in "$1/MANIFEST.sha256" "$1/freeze_manifest.json"; do
        [ -f "$file" ] && [ -s "$file" ] && [ ! -L "$file" ] || return 2
    done
    LC_ALL=C HARO_LIMIT_IN="$2" HARO_TEMP_IN="$3" \
        awk -f "$1/power_guard.awk" -f "$1/require_guard.awk" </dev/null
}
