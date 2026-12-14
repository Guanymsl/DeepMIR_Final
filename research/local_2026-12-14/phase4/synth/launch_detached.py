"""Launch a command fully detached from the Claude session's process tree via WMI Win32_Process.Create
(parent becomes the WMI provider host, so a tree-kill of the session's shells cannot reach it).
Window hidden (ShowWindow=0). Prints the new PID. usage: python launch_detached.py CWD CMD..."""
import subprocess, sys
cwd, cmd = sys.argv[1], subprocess.list2cmdline(sys.argv[2:])
ps = ("$si = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ShowWindow=[uint16]0}; "
      "$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments "
      "@{CommandLine=$env:DETACH_CMD; CurrentDirectory=$env:DETACH_CWD; ProcessStartupInformation=$si}; "
      "Write-Output \"$($r.ReturnValue) $($r.ProcessId)\"")
out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], capture_output=True, text=True,
                     creationflags=0x08000000,  # CREATE_NO_WINDOW (no console flash when started from pythonw / a task)
                     env={**__import__("os").environ, "DETACH_CMD": cmd, "DETACH_CWD": cwd})
print(out.stdout.strip(), out.stderr.strip()[:300])
