param(
    [ValidateSet('cpu','cuda')][string]$Device = 'cpu',
    [ValidateSet('online','offline','disabled')][string]$WandbMode = 'online'
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:WANDB_BASE_URL = 'https://api.wandb.ai'
$root = 'assignment_quick_sweep'
New-Item -ItemType Directory -Force -Path $root | Out-Null
$environments = @('CartPole-v1','Acrobot-v1','MountainCar-v0')
$algorithms = @('ddqn')
$variants = @(
    @{ Name='baseline'; Key=''; Value='' },
    @{ Name='gamma_095'; Key='gamma'; Value='0.95' },
    @{ Name='epsilon_slow'; Key='eps-decay'; Value='slow' },
    @{ Name='lr_alt'; Key='lr'; Value='0.0001' },
    @{ Name='memory_10000'; Key='memory-size'; Value='10000' },
    @{ Name='batch_32'; Key='batch-size'; Value='32' }
)
$count = 0
foreach ($envName in $environments) {
    foreach ($algo in $algorithms) {
        foreach ($variant in $variants) {
            $count++
            $name = "${envName}_${algo}_$($variant.Name)_s42_${Device}"
            $dir = Join-Path $root $name
            New-Item -ItemType Directory -Force -Path $dir | Out-Null
            $checkpoint = Join-Path $dir 'model.pt'
            $trained = Join-Path $dir 'training.done'
            $tested = Join-Path $dir 'testing.done'
            $recorded = Join-Path $dir 'recording.done'
            $epochs = 50
            $decay = '1000'
            $lr = '0.0005'
            $memory = '50000'
            $batch = '128'
            $tau = '0.005'
            if ($envName -eq 'MountainCar-v0') {
                $epochs = 100; $decay = '10000'; $lr = '0.001'
                $memory = '100000'; $batch = '64'; $tau = '0.01'
            }
            $gamma = '0.99'
            switch ($variant.Key) {
                'gamma' { $gamma = $variant.Value }
                'eps-decay' { if ($envName -eq 'MountainCar-v0') { $decay = '30000' } else { $decay = '3000' } }
                'lr' { $lr = $variant.Value }
                'memory-size' { $memory = $variant.Value }
                'batch-size' { $batch = $variant.Value }
            }
            Write-Host "[$count/18] $name" -ForegroundColor Cyan
            if (!(Test-Path $trained) -or !(Test-Path $checkpoint)) {
                Remove-Item $tested,$recorded -ErrorAction SilentlyContinue
                & py train.py --env $envName --algo $algo --episodes $epochs --seed 42 --gamma $gamma --eps-decay $decay --lr $lr --memory-size $memory --batch-size $batch --tau $tau --device $Device --wandb-mode $WandbMode --run-name $name --checkpoint-path $checkpoint
                if ($LASTEXITCODE -ne 0) { throw "Training failed: $name" }
                if (!(Test-Path $checkpoint)) { throw "Checkpoint missing: $name" }
                Set-Content $trained 'completed'
            } else { Write-Host 'Training already complete; skipping.' }
            if (!(Test-Path $tested)) {
                & py test.py --env $envName --algo $algo --checkpoint $checkpoint --episodes 100 --seed 1042 --output-dir $dir --wandb-mode $WandbMode --run-name "${name}_test"
                if ($LASTEXITCODE -ne 0) { throw "Testing failed: $name" }
                Set-Content $tested 'completed'
            }

        }
    }
}
$summary = foreach ($dir in Get-ChildItem $root -Directory) {
    if (!(Test-Path (Join-Path $dir.FullName 'testing.done'))) { continue }
    foreach ($csv in Get-ChildItem $dir.FullName -Filter '*_durations.csv') {
        $rows = @(Import-Csv $csv.FullName)
        if ($rows.Count -ne 100) { continue }
        $reward = @($rows | ForEach-Object { [double]::Parse($_.reward,[Globalization.CultureInfo]::InvariantCulture) })
        $mean = ($reward | Measure-Object -Average).Average
        $variance = (($reward | ForEach-Object { [math]::Pow($_ - $mean,2) }) | Measure-Object -Average).Average
        [pscustomobject]@{ Run=$dir.Name; Environment=($dir.Name -split '_')[0]; Algorithm=($dir.Name -split '_')[1]; Device=($dir.Name -split '_')[-1]; Episodes=$rows.Count; MeanReward=$mean; StdReward=[math]::Sqrt($variance); Checkpoint=(Join-Path $dir.FullName 'model.pt') }
    }
}
$summary | Export-Csv (Join-Path $root 'summary.csv') -NoTypeInformation
$summary | Where-Object { $_.Device -eq $Device } | Group-Object Environment,Algorithm | ForEach-Object { $_.Group | Sort-Object MeanReward -Descending | Select-Object -First 1 } | Export-Csv (Join-Path $root "best_configs_${Device}.csv") -NoTypeInformation
Write-Host "Done. Review $root/summary.csv and best_configs_${Device}.csv" -ForegroundColor Green
