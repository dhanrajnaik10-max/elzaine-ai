; Elzaine AI v0.0.4 — Production Inno Setup Installer Script
; Produces: package\ElzaineAI-Setup-v0.0.4.exe
; Per-user install ({localappdata}) avoids UAC errors & matches core/__init__.py USER_ROOT.

#define AppName "Elzaine AI"
#define AppVersion "0.0.4"
#define AppPublisher "Elzaine AI"
#define AppURL "https://github.com/dhanrajnaik10-max/elzaine-ai"
#define AppExeName "ElzaineAI.exe"

[Setup]
AppId={{9B7D1A4C-2F63-4E08-9415-004E1ZA1NE04}}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}
AppUpdatesURL={#AppURL}
DefaultDirName={localappdata}\Programs\ElzaineAI
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
OutputDir=..\package
OutputBaseFilename=ElzaineAI-Setup-v{#AppVersion}
SetupIconFile=..\ui\logo.ico
UninstallDisplayIcon={app}\{#AppExeName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\ElzaineAI\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[InstallDelete]
; Remove empty legacy {app}\ui folder created by the initial v0.0.4 build
Type: dirifempty; Name: "{app}\ui"

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExeName}"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(AppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Clean app binaries; preserve downloaded models unless user removes %LOCALAPPDATA%\ElzaineAI manually.
Type: filesandordirs; Name: "{app}\__pycache__"
