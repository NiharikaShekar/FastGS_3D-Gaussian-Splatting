$PYTHON = "C:\fastgs_env\python.exe"
$BASE = "C:\Opt\Niharika\CV\FastGS"
Set-Location $BASE

function Run-Scene {
    param($JobId, $Args)
    $env:OAR_JOB_ID = $JobId
    $env:CUDA_VISIBLE_DEVICES = "0"
    Write-Host "========================================"
    Write-Host "TRAINING: $JobId  $(Get-Date -Format 'HH:mm:ss')"
    Write-Host "========================================"
    & $PYTHON train.py @Args
}

# --- TRAINING ---
Run-Scene "uic_logo" @("-s","./datasets/uic_logo","--densification_interval","500","--optimizer_type","default","--test_iterations","30000","--grad_abs_thresh","0.001")
Run-Scene "bench"    @("-s","./datasets/bench","--densification_interval","500","--optimizer_type","default","--test_iterations","30000","--grad_abs_thresh","0.001")

# --- RENDERING ---
Write-Host "========================================"
Write-Host "RENDERING  $(Get-Date -Format 'HH:mm:ss')"
Write-Host "========================================"
& $PYTHON render.py -m "output/uic_logo"
& $PYTHON render.py -m "output/bench"

Write-Host "========================================"
Write-Host "ALL DONE  $(Get-Date -Format 'HH:mm:ss')"
Write-Host "========================================"
