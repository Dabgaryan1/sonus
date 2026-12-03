const { app, BrowserWindow } = require("electron");

//creates sonus desktop window
function createWindow() {
    const win = new BrowserWindow({
        width: 200,
        height: 800,
        title: "Sonus",
        webPreferences: {
            nodeIntegration: false,
            contextIsolation: true
        }
    });

    win.loadURL("http://localhost:5173");
}

//creates the window once Electron is ready
app.whenReady().then(() => {
    createWindow();
});

//quits app when all windows are closed
app.on("window-all-closed", () => {
    if (process.platform !== "darwin") {
        app.quit();
    }
});