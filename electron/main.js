const { app, BrowserWindow } = require("electron");
const { spawn } = require("child_process");
const path = require("path");

let backendProcess;

const backendPath = app.isPackaged
    ? path.join(process.resourcesPath, "backend", "sonus-backend.exe")
    : path.join(__dirname, "../dist/sonus-backend/sonus-backend.exe");

const frontendPath = app.isPackaged
    ? path.join(process.resourcesPath, "frontend", "index.html")
    : path.join(__dirname, "../frontend/dist/index.html");

//creates sonus desktop window
function createWindow() {
    const win = new BrowserWindow({
        width: 600,
        height: 800,
        title: "Sonus",
        webPreferences: {
            nodeIntegration: false,
            contextIsolation: true
        }
    });

    win.loadFile(frontendPath).catch(console.error);
    //win.webContents.openDevTools({ mode: "detach" });
}

//creates the window once Electron & FastAPI are ready
app.whenReady().then(async () => {
    try {
        startBackend();
        await waitForBackend();
        createWindow();
    } catch (error) {
        console.error(error);
        app.quit();
    }
});

//quits app when all windows are closed
app.on("window-all-closed", () => {
    if (process.platform !== "darwin") {
        app.quit();
    }
});

function startBackend() {
    // Store the database in a writable application data directory.
    const databasePath = path.join(
        app.getPath("userData"),
        "sonus.db"
    );

    backendProcess = spawn(backendPath, [], {
        windowsHide: true,
        stdio: "inherit",
        env: {
            ...process.env,
            SONUS_DB_PATH: databasePath
        }
    });

    backendProcess.on("error", (error) => {
        console.error(error);
    });
}

//stops backend when app is closed
app.on("before-quit", () => {
    if (backendProcess) {
        backendProcess.kill();
    }
});

//check if backend is running
async function waitForBackend() {
    for (let i = 0; i < 60; i++) {
        try {
            const response = await fetch(
                "http://127.0.0.1:8000/"
            );

            if (response.ok) {
                return;
            }
        } catch {
            //backend is not ready yet
        }

        await new Promise(resolve => setTimeout(resolve, 1000));
    }

    throw new Error("Backend failed to start");
}