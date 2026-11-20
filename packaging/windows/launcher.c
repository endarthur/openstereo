/* OpenStereo.exe - starts the bundled Python (python\pythonw.exe) with
 * "-I -m openstereo", passing on any command-line arguments (e.g. a file
 * dropped on the icon), with OPENSTEREO_PLUGIN_PATH pointing to the plugins
 * folder next to it. No console window. Errors are shown in a message box.
 *
 * Cross-compiled from Linux with zig (see build_bundle.sh):
 *   zig cc -target x86_64-windows-gnu -municode -Wl,--subsystem,windows -Os launcher.c openstereo.rc
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wchar.h>

#define BUF 32768

static void fail(const wchar_t *what, const wchar_t *path)
{
    wchar_t msg[BUF + 256];
    swprintf(msg, BUF + 256, L"%ls\n\n%ls\n\nWindows error %lu.", what, path, GetLastError());
    MessageBoxW(NULL, msg, L"OpenStereo", MB_OK | MB_ICONERROR);
}

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE prev, PWSTR cmd, int show)
{
    (void)inst; (void)prev; (void)cmd; (void)show;
    static wchar_t dir[BUF], exe[BUF], line[2 * BUF];

    DWORD n = GetModuleFileNameW(NULL, dir, BUF);
    if (n == 0 || n >= BUF) {
        fail(L"Cannot find the location of OpenStereo.exe.", L"");
        return 1;
    }
    wchar_t *slash = wcsrchr(dir, L'\\');
    if (slash) *slash = L'\0';
    swprintf(exe, BUF, L"%ls\\python\\pythonw.exe", dir);
    if (GetFileAttributesW(exe) == INVALID_FILE_ATTRIBUTES) {
        fail(L"The bundled Python was not found. Keep OpenStereo.exe inside its folder "
             L"(next to the 'python' folder).", exe);
        return 1;
    }

    /* arguments after argv[0], exactly as typed (quoting preserved) */
    const wchar_t *args = GetCommandLineW();
    if (*args == L'"') {
        args++;
        while (*args && *args != L'"') args++;
        if (*args) args++;
    } else {
        while (*args && *args != L' ' && *args != L'\t') args++;
    }
    while (*args == L' ' || *args == L'\t') args++;

    /* plugins: the folder next to OpenStereo.exe, before any folders the user set */
    static wchar_t plug[2 * BUF], oldpath[BUF];
    DWORD np = GetEnvironmentVariableW(L"OPENSTEREO_PLUGIN_PATH", oldpath, BUF);
    if (np > 0 && np < BUF)
        swprintf(plug, 2 * BUF, L"%ls\\plugins;%ls", dir, oldpath);
    else
        swprintf(plug, 2 * BUF, L"%ls\\plugins", dir);
    SetEnvironmentVariableW(L"OPENSTEREO_PLUGIN_PATH", plug);

    swprintf(line, 2 * BUF, L"\"%ls\" -I -m openstereo %ls", exe, args);

    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof si);
    si.cb = sizeof si;
    ZeroMemory(&pi, sizeof pi);
    if (!CreateProcessW(exe, line, NULL, NULL, FALSE, 0, NULL, NULL, &si, &pi)) {
        fail(L"Could not start the bundled Python.", exe);
        return 1;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return 0;
}
