$ErrorActionPreference = "Stop"

$TaskName = "MiniAI-AutoTrain-OnLogon"
$BatPath = "E:\mini_ai\auto_train_on_boot.bat"
$WorkingDir = "E:\mini_ai"

$Action = New-ScheduledTaskAction -Execute "cmd.exe" -Argument "/c `"$BatPath`"" -WorkingDirectory $WorkingDir
$Trigger = New-ScheduledTaskTrigger -AtLogOn
$Trigger.Delay = "PT1M"
$Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 2) -MultipleInstances IgnoreNew
$Principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $TaskName -Action $Action -Trigger $Trigger -Settings $Settings -Principal $Principal -Description "Automatically trains Mini AI (train_word_v4.py and train_v3.py) 1 minute after Windows logon." -Force | Out-Null

Get-ScheduledTask -TaskName $TaskName | Select-Object TaskName, State
