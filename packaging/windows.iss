[Setup]
AppId=qleapai.d-band-studio
AppName=d-Band Studio
AppVersion=1.0.0
DefaultDirName={localappdata}\Programs\d-Band Studio
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
DisableProgramGroupPage=yes
DisableDirPage=yes
WizardStyle=modern
OutputDir=..\dist
OutputBaseFilename=d-Band-Studio-Windows-x64-Setup
Compression=lzma2/fast
SolidCompression=yes
UninstallDisplayIcon={app}\runtime\pythonw.exe
[Files]
Source: "..\build\payload\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
[Icons]
Name: "{autoprograms}\d-Band Studio"; Filename: "{app}\runtime\pythonw.exe"; Parameters: """{app}\desktop.py"""
Name: "{autodesktop}\d-Band Studio"; Filename: "{app}\runtime\pythonw.exe"; Parameters: """{app}\desktop.py"""
[Run]
Filename: "{app}\runtime\pythonw.exe"; Parameters: """{app}\desktop.py"""; Description: "Open d-Band Studio"; Flags: nowait postinstall skipifsilent
