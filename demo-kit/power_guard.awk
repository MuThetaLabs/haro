# POSIX awk. Set LC_ALL=C. Return a canonical digit string or "!".
function haro_digits(s) {
    return s ~ /^[0-9]+([.][0-9]+)?$/
}
function haro_mw(s,    parts, frac, v) {
    if (!haro_digits(s)) return "!"
    split(s, parts, "[.]")
    frac = parts[2] ""
    if (substr(frac, 4) ~ /[1-9]/) return "!"
    v = parts[1] substr(frac "000", 1, 3)
    sub(/^0+/, "", v)
    return length(v) ? v : "0"
}
function haro_temp(s,    parts, whole) {
    if (!haro_digits(s)) return 0
    split(s, parts, "[.]")
    whole = parts[1] ""
    sub(/^0+/, "", whole)
    if (length(whole) > 2) return 0
    return (whole + 0 < 83 || (whole + 0 == 83 && parts[2] !~ /[1-9]/))
}
function haro_linux_start(pl, temp, have_list, have_json) {
    return ("b" have_list == "b1" && "b" have_json == "b1" &&
            "m" haro_mw(pl) == "m250000" && haro_temp(temp))
}
