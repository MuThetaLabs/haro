BEGIN {
    if (!haro_linux_start(ENVIRON["HARO_LIMIT_IN"], ENVIRON["HARO_TEMP_IN"], 1, 1)) exit 2
    exit 0
}
