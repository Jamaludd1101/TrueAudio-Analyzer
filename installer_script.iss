; Skrip Inno Setup untuk TrueAudio Analyzer

#define MyAppName "TrueAudio Analyzer"
#define MyAppVersion "1.0.0"
#define MyAppPublisher "TrueAudio Dev"
#define MyAppExeName "TrueAudioAnalyzer.exe"

[Setup]
; ID unik aplikasi (jangan diubah saat merilis update versi berikutnya)
AppId={{8E4A9B21-4C3D-4F1A-9B72-1D6E8F0A2C45}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
; Lokasi output file installer dan nama filenya
OutputDir=installer_output
OutputBaseFilename=TrueAudioAnalyzer_Setup_v{#MyAppVersion}
; Ikon file installer Setup.exe & daftar Installed Apps Windows
SetupIconFile=assets\icon.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName} {#MyAppVersion}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
; Menyalin seluruh isi folder hasil build PyInstaller (--onedir)
Source: "dist\TrueAudioAnalyzer\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
