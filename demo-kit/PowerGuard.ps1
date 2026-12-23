# Return canonical milliwatts as a digit string. An invalid or fractional mW value yields null.
function ConvertTo-HaroMilliwatt {
    param([object] $Field)
    if ($Field -isnot [string] -or $Field -cnotmatch '\A[0-9]+(?:\.[0-9]+)?\z') { return $null }
    $parts = $Field.Split([char]'.')
    $digits = if ($parts.Length -eq 2) { $parts[1] } else { '' }
    if ($digits.Length -gt 3 -and $digits.Substring(3) -cmatch '[1-9]') { return $null }
    $suffix = $digits.PadRight(3, [char]'0').Substring(0, 3)
    $mw = ($parts[0] + $suffix).TrimStart([char]'0')
    if ($mw.Length -eq 0) { return '0' }
    return $mw
}
function Test-HaroTemperature {
    param([object] $Field)
    if ($Field -isnot [string] -or $Field -cnotmatch '\A[0-9]+(?:\.[0-9]+)?\z') { return $false }
    $parts = $Field.Split([char]'.')
    $whole = $parts[0].TrimStart([char]'0')
    if ($whole.Length -gt 2) { return $false }
    $c = [string]::CompareOrdinal($whole.PadLeft(2, [char]'0'), '83')
    return ($c -lt 0 -or ($c -eq 0 -and ($parts.Length -eq 1 -or $parts[1] -cnotmatch '[1-9]')))
}
function Test-HaroWindowsStart {
    param([object] $Limit, [object] $Temp, [object] $BatteryStatus,
          [object] $HasList, [object] $HasJson)
    if ($HasList -isnot [bool] -or $HasJson -isnot [bool] -or !$HasList -or !$HasJson) { return $false }
    if ($null -eq $BatteryStatus -or
        ![string]::Equals([string]$BatteryStatus, '2', [StringComparison]::Ordinal)) { return $false }
    $mw = ConvertTo-HaroMilliwatt $Limit
    return ([string]::Equals($mw, '80000', [StringComparison]::Ordinal) -and (Test-HaroTemperature $Temp))
}
function Test-HaroSealFile {
    param([string] $Path)
    try {
        $entry = Get-Item -LiteralPath $Path -Force -ErrorAction Stop
        return ($entry -is [IO.FileInfo] -and $entry.Length -gt 0 -and
            ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint) -eq 0)
    } catch { return $false }
}
function Assert-HaroStart {
    param([string] $KitRoot, [object] $Limit, [object] $Temp, [object] $BatteryStatus)
    $list = Test-HaroSealFile (Join-Path $KitRoot 'MANIFEST.sha256')
    $json = Test-HaroSealFile (Join-Path $KitRoot 'freeze_manifest.json')
    if (!(Test-HaroWindowsStart $Limit $Temp $BatteryStatus $list $json)) {
        throw 'Haro startup blocked by telemetry or missing seal'
    }
}
