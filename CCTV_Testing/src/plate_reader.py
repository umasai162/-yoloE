"""Local plate reading with Windows OCR. Only candidate crops reach the OCR process."""
import base64
import re
import subprocess

import cv2

_OCR = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder,Windows.Foundation,ContentType=WindowsRuntime] | Out-Null
$method = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and $_.GetGenericArguments().Count -eq 1
} | Select-Object -First 1
function Wait-WinResult($op, $type) {
    $method.MakeGenericMethod($type).Invoke($null,@($op)).GetAwaiter().GetResult()
}
$bytes = [Convert]::FromBase64String([Console]::ReadLine())
$stream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream([IO.MemoryStream]::new($bytes))
$d = Wait-WinResult ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$b = Wait-WinResult ($d.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
$r = Wait-WinResult ($engine.RecognizeAsync($b)) ([Windows.Media.Ocr.OcrResult])
$r.Text
"""


def read_plate(crop):
    if not crop.size or crop.shape[1] < 24:
        return "Unreadable"
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    scale = min(5, 500 / gray.shape[1])
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.copyMakeBorder(gray, 16, 16, 16, 16, cv2.BORDER_REPLICATE)
    data = cv2.imencode(".png", cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))[1]
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", _OCR],
            input=base64.b64encode(data) + b"\n", capture_output=True, timeout=12,
            check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return "OCR unavailable"
    text = re.sub("[^A-Z0-9]", "", result.stdout.decode(errors="ignore").upper())
    if re.fullmatch(r"[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{4}|\d{2}BH\d{4}[A-Z]{1,2}", text):
        return text
    return "Unreadable"


def plate_for_truck(frame, truck, trucks, plates):
    """Skip ambiguous plates shared by overlapping truck rectangles."""
    def contains(box, x, y):
        return box[0] <= x <= box[2] and box[1] <= y <= box[3]

    for x1, y1, x2, y2 in sorted(plates, key=lambda p: p[2]-p[0], reverse=True):
        x, y = (x1+x2)/2, (y1+y2)/2
        if contains(truck, x, y) and sum(contains(t, x, y) for t in trucks) == 1:
            return read_plate(frame[max(0,int(y1)-2):int(y2)+2, max(0,int(x1)-2):int(x2)+2])
    return "Not detected"
