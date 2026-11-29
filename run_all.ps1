 
$ErrorActionPreference = "Stop"

$environments = @(
    "CartPole-v1",
    "Acrobot-v1",
    "MountainCar-v0"
)

$algorithms = @("dqn", "ddqn")

foreach ($envName in $environments) {
    foreach ($algo in $algorithms) {

        $checkpoint = "checkpoints/${envName}_${algo}.pt"

        if (!(Test-Path $checkpoint)) {

            py train.py --env $envName --algo $algo

            if ($LASTEXITCODE -ne 0) {
                throw "Training failed"
            }
        }

        py test.py --env $envName --algo $algo --episodes 100

        if ($LASTEXITCODE -ne 0) {
            throw "Testing failed"
        }

        py record.py --env $envName --algo $algo --episodes 1 --max-steps 0

        if ($LASTEXITCODE -ne 0) {
            throw "Recording failed"
        }
    }
}
