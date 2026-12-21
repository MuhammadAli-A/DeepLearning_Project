$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (!(Test-Path "spamshield-v1.pt")) { throw "Missing spamshield-v1.pt. Run train.py and evaluate.py." }
foreach ($port in 8123,8511) {
    if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) { throw "Port $port already occupied" }
}
$api = Start-Process -WindowStyle Hidden -FilePath $python -ArgumentList "-m uvicorn api:app --host 127.0.0.1 --port 8123 --no-access-log" -RedirectStandardError api.log -PassThru
$ui = Start-Process -WindowStyle Hidden -FilePath $python -ArgumentList "-m streamlit run ui.py --server.address 127.0.0.1 --server.port 8511 --server.headless true --browser.gatherUsageStats false" -RedirectStandardError ui.log -PassThru
Write-Output "API PID $($api.Id) UI PID $($ui.Id)"
for ($i=0; $i -lt 45; $i++) {
    if ($api.HasExited -or $ui.HasExited) { throw "Startup failed. Check api.log and ui.log" }
    try {
        Invoke-RestMethod http://127.0.0.1:8123/health | Out-Null
        Invoke-RestMethod http://127.0.0.1:8511/_stcore/health | Out-Null
        Write-Output "Ready at http://127.0.0.1:8511"
        return
    } catch { Start-Sleep -Seconds 1 }
}
throw "Startup timed out. Check api.log and ui.log"
