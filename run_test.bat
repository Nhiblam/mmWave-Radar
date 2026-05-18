@echo off
setlocal

set "REPO=F:\Projects\CMPE195 Project\group-project-group-30"
set "GIT_BASH=C:\Program Files\Git\bin\bash.exe"

set "ENDPOINT=a2p2tbg0tt0naq-ats.iot.us-east-2.amazonaws.com"
set "TOPIC=radar/frames"
set "CA=certs/AmazonRootCA1.pem"
set "CERT=certs/ec2-cert.pem.crt"
set "KEY=certs/ec2-private.pem.key"
set "LOG_DIR=logs/log7"
set "SPEED=0.5"
set "WS_URL=ws://127.0.0.1:8765/ws/frames"

start "Terminal 1 - AWS DB Bridge" "%GIT_BASH%" --login -i -c "cd '/f/Projects/CMPE195 Project/group-project-group-30' && source venv/Scripts/activate && rm -f radar.db && python src/aws_db_bridge.py --endpoint %ENDPOINT% --topic %TOPIC% --ca %CA% --cert %CERT% --key %KEY% --db radar.db; status=$?; echo; echo [Terminal 1] exited with status $status; echo Press Enter to close...; read"

timeout /t 2 /nobreak >nul

start "Terminal 2 - Log Replay" "%GIT_BASH%" --login -i -c "cd '/f/Projects/CMPE195 Project/group-project-group-30' && source venv/Scripts/activate && python src/aws_log_replay_publisher.py --endpoint %ENDPOINT% --topic %TOPIC% --ca %CA% --cert %CERT% --key %KEY% --log-dir %LOG_DIR% --speed %SPEED% --loop; status=$?; echo; echo [Terminal 2] exited with status $status; echo Press Enter to close...; read"

timeout /t 2 /nobreak >nul

start "Terminal 3 - WebSocket Server" "%GIT_BASH%" --login -i -c "cd '/f/Projects/CMPE195 Project/group-project-group-30' && source venv/Scripts/activate && export RADAR_REPLAY_SPEED=%SPEED% && python src/server_ws.py; status=$?; echo; echo [Terminal 3] exited with status $status; echo Press Enter to close...; read"

timeout /t 2 /nobreak >nul

start "Terminal 4 - Viewer" "%GIT_BASH%" --login -i -c "cd '/f/Projects/CMPE195 Project/group-project-group-30' && source venv/Scripts/activate && python src/main_live.py --ws-url %WS_URL%; status=$?; echo; echo [Terminal 4] exited with status $status; echo Press Enter to close...; read"

echo Launched all 4 terminals.
endlocal
