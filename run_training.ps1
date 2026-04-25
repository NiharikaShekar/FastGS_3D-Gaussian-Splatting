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
Run-Scene "bicycle"   @("-s","./datasets/mipnerf360/bicycle","-i","images","--eval","--densification_interval","500","--optimizer_type","default","--test_iterations","30000","--grad_abs_thresh","0.0012")
Run-Scene "flowers"   @("-s","./datasets/mipnerf360/flowers","-i","images","--eval","--densification_interval","500","--optimizer_type","default","--test_iterations","30000","--dense","0.005","--grad_abs_thresh","0.0015")
Run-Scene "garden"    @("-s","./datasets/mipnerf360/garden","-i","images","--eval","--densification_interval","500","--optimizer_type","default","--test_iterations","30000","--highfeature_lr","0.02","--loss_thresh","0.06","--grad_abs_thresh","0.0008")
Run-Scene "stump"     @("-s","./datasets/mipnerf360/stump","-i","images","--eval","--densification_interval","500","--optimizer_type","default","--test_iterations","30000","--dense","0.004","--grad_abs_thresh","0.0015")
Run-Scene "treehill"  @("-s","./datasets/mipnerf360/treehill","-i","images","--eval","--densification_interval","500","--optimizer_type","default","--test_iterations","30000","--dense","0.01","--grad_abs_thresh","0.002")
Run-Scene "room"      @("-s","./datasets/mipnerf360/room","-i","images","--eval","--densification_interval","500","--optimizer_type","default","--test_iterations","30000","--highfeature_lr","0.02","--grad_abs_thresh","0.0008")
Run-Scene "counter"   @("-s","./datasets/mipnerf360/counter","-i","images","--eval","--densification_interval","500","--optimizer_type","default","--test_iterations","30000","--highfeature_lr","0.02","--grad_abs_thresh","0.0008")
Run-Scene "kitchen"   @("-s","./datasets/mipnerf360/kitchen","-i","images","--eval","--densification_interval","500","--optimizer_type","default","--test_iterations","30000","--highfeature_lr","0.02","--grad_abs_thresh","0.0006")
Run-Scene "bonsai"    @("-s","./datasets/mipnerf360/bonsai","-i","images","--eval","--densification_interval","500","--optimizer_type","default","--test_iterations","30000","--highfeature_lr","0.02","--grad_abs_thresh","0.0006")
Run-Scene "truck"     @("-s","./datasets/tanksandtemples/truck","--eval","--densification_interval","500","--optimizer_type","default","--test_iterations","30000","--highfeature_lr","0.04","--grad_abs_thresh","0.0009","--mult","0.7")
Run-Scene "train"     @("-s","./datasets/tanksandtemples/train","--eval","--densification_interval","500","--optimizer_type","default","--test_iterations","30000","--highfeature_lr","0.042","--grad_abs_thresh","0.0015","--dense","0.01","--mult","0.7")
Run-Scene "playroom"  @("-s","./datasets/db/playroom","--eval","--densification_interval","500","--optimizer_type","default","--test_iterations","30000","--highfeature_lr","0.0015","--dense","0.003","--mult","0.7")
Run-Scene "drjohnson" @("-s","./datasets/db/drjohnson","--eval","--densification_interval","500","--optimizer_type","default","--test_iterations","30000","--highfeature_lr","0.0025","--grad_abs_thresh","0.0012","--dense","0.013","--mult","0.7")

# --- RENDERING ---
Write-Host "========================================"
Write-Host "RENDERING ALL SCENES  $(Get-Date -Format 'HH:mm:ss')"
Write-Host "========================================"
$env:CUDA_VISIBLE_DEVICES = "0"
foreach ($scene in @("bicycle","flowers","garden","stump","treehill","room","counter","kitchen","bonsai")) {
    Write-Host "Rendering $scene..."
    & $PYTHON render.py -m "output/$scene" --skip_train
}
foreach ($scene in @("truck","train","playroom","drjohnson")) {
    Write-Host "Rendering $scene..."
    & $PYTHON render.py -m "output/$scene" --skip_train --mult 0.7
}

# --- METRICS ---
Write-Host "========================================"
Write-Host "COMPUTING METRICS  $(Get-Date -Format 'HH:mm:ss')"
Write-Host "========================================"
foreach ($scene in @("bicycle","flowers","garden","stump","treehill","room","counter","kitchen","bonsai","truck","train","playroom","drjohnson")) {
    Write-Host "Metrics for $scene..."
    & $PYTHON metrics.py -m "output/$scene"
}

Write-Host "========================================"
Write-Host "ALL DONE  $(Get-Date -Format 'HH:mm:ss')"
Write-Host "========================================"
