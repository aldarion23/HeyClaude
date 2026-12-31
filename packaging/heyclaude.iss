; Inno Setup recipe for the Hey Claude installer. Run through packaging\build.ps1.
; A test build (ISCC /DTestBuild) installs beside a running Hey Claude without touching it.

#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif

[Setup]
#ifdef TestBuild
AppId={{5B0E3B52-93B8-4E0D-A1C7-TEST00000001}
AppName=Hey Claude (test build)
OutputBaseFilename=HeyClaude-Setup-test
Compression=none
#else
Compression=lzma2/normal
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=4
AppId={{5B0E3B52-93B8-4E0D-A1C7-2F6D9C4E7A10}
AppName=Hey Claude
OutputBaseFilename=HeyClaude-Setup-{#AppVersion}
; Ask to close a running Hey Claude before installing or uninstalling.
AppMutex=HeyClaudeVoice
#endif
AppVersion={#AppVersion}
DefaultDirName={localappdata}\Programs\HeyClaude
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
SetupIconFile=heyclaude.ico
UninstallDisplayIcon={app}\HeyClaude.exe
InfoBeforeFile=install-notes.txt
WizardStyle=modern

[Files]
Source: "..\dist\HeyClaude\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion
Source: "install-notes.txt"; DestDir: "{app}"; DestName: "Read me.txt"; Flags: ignoreversion
Source: "..\LICENSE"; DestDir: "{app}"; DestName: "License.txt"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\Hey Claude"; Filename: "{app}\HeyClaude.exe"

[Run]
Filename: "{app}\HeyClaude.exe"; Description: "Start Hey Claude now"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; The NVIDIA libraries the program fetched for itself.
Type: filesandordirs; Name: "{localappdata}\HeyClaude\nvidia"

[UninstallRun]
; Removes the start-with-Windows shortcut, but only if it points at this installation.
Filename: "{app}\HeyClaude.exe"; Parameters: "--remove-autostart"; RunOnceId: "RemoveAutostart"; Flags: runhidden
