package org.embodiedar.demo;

import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraManager;
import android.net.Uri;
import android.os.Bundle;
import android.os.SystemClock;
import android.webkit.ConsoleMessage;
import android.webkit.JavascriptInterface;
import android.webkit.PermissionRequest;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.view.WindowManager;

import org.json.JSONObject;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.FilterInputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Collections;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class MainActivity extends Activity implements SensorEventListener {
    private static final String HOST = "appassets.androidplatform.net";
    private static final int CAMERA_PERMISSION = 7;
    private static final int OPEN_MODEL = 9;
    private final ExecutorService network = Executors.newFixedThreadPool(3);
    private WebView web;
    private PermissionRequest pendingCamera;
    private SensorManager sensors;
    private volatile float[] gravity;
    private volatile float[] deviceRotation;
    private volatile long rotationTime;
    private volatile int sensorEpoch;
    private double focalRatio = .76;
    private ValueCallback<Uri[]> modelFile;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        sensors = getSystemService(SensorManager.class);
        focalRatio = cameraFocalRatio();
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        getWindow().setStatusBarColor(Color.rgb(239, 238, 231));
        getWindow().setNavigationBarColor(Color.rgb(239, 238, 231));
        getWindow().getDecorView().setSystemUiVisibility(0x2000 | 0x10);
        web = new WebView(this);
        web.setBackgroundColor(Color.rgb(239, 238, 231));
        web.getSettings().setJavaScriptEnabled(true);
        web.getSettings().setDomStorageEnabled(true);
        web.getSettings().setAllowFileAccess(false);
        web.getSettings().setAllowContentAccess(true);
        web.addJavascriptInterface(new TaskBridge(), "EmbodiedAndroid");
        web.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                return !local(request.getUrl());
            }

            @Override
            public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
                Uri url = request.getUrl();
                if (!local(url)) return missing();
                String path = url.getPath();
                if ("/sim-stream".equals(path)) return simulationStream(url.getQueryParameter("server"));
                if (path == null || !path.matches("/[a-zA-Z0-9_./-]+") || path.contains("..")) return missing();
                String type = path.endsWith(".html") ? "text/html"
                    : path.endsWith(".js") ? "application/javascript"
                    : path.endsWith(".css") ? "text/css"
                    : path.endsWith(".json") ? "application/json"
                    : path.endsWith(".png") ? "image/png" : "text/plain";
                try {
                    return new WebResourceResponse(type, "UTF-8", getAssets().open("web" + path));
                } catch (IOException error) {
                    return missing();
                }
            }
        });
        web.setWebChromeClient(new WebChromeClient() {
            @Override
            public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> selection, FileChooserParams params) {
                if (modelFile != null) modelFile.onReceiveValue(null);
                modelFile = selection;
                Intent picker = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                picker.setType("*/*");
                picker.addCategory(Intent.CATEGORY_OPENABLE);
                try {
                    startActivityForResult(picker, OPEN_MODEL);
                } catch (Exception error) {
                    modelFile.onReceiveValue(null);
                    modelFile = null;
                }
                return true;
            }

            @Override
            public boolean onConsoleMessage(ConsoleMessage message) {
                if (message.messageLevel() == ConsoleMessage.MessageLevel.ERROR) {
                    android.util.Log.e("EmbodiedAR", message.message() + " (" + message.lineNumber() + ")");
                }
                return true;
            }

            @Override
            public void onPermissionRequest(PermissionRequest request) {
                if (!local(request.getOrigin())
                    || !Arrays.asList(request.getResources()).contains(PermissionRequest.RESOURCE_VIDEO_CAPTURE)) {
                    request.deny();
                } else if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                    request.grant(new String[]{PermissionRequest.RESOURCE_VIDEO_CAPTURE});
                } else {
                    if (pendingCamera != null) pendingCamera.deny();
                    pendingCamera = request;
                    requestPermissions(new String[]{Manifest.permission.CAMERA}, CAMERA_PERMISSION);
                }
            }
            @Override
            public void onPermissionRequestCanceled(PermissionRequest request) {
                if (pendingCamera == request) pendingCamera = null;
            }
        });
        setContentView(web);
        web.loadUrl("https://" + HOST + "/index.html");
    }

    private double cameraFocalRatio() {
        CameraManager manager = getSystemService(CameraManager.class);
        try {
            for (String id : manager.getCameraIdList()) {
                CameraCharacteristics camera = manager.getCameraCharacteristics(id);
                if (!Integer.valueOf(CameraCharacteristics.LENS_FACING_BACK).equals(camera.get(CameraCharacteristics.LENS_FACING))) {
                    continue;
                }
                android.util.SizeF sensor = camera.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE);
                float[] focal = camera.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS);
                if (sensor != null && focal != null && focal.length > 0) {
                    double ratio = focal[0] / Math.max(sensor.getWidth(), sensor.getHeight());
                    if (ratio > .48 && ratio < 1.5) return ratio;
                }
            }
        } catch (Exception ignored) {}
        return .76;
    }

    @Override
    protected void onResume() {
        super.onResume();
        Sensor sensor = sensors.getDefaultSensor(Sensor.TYPE_GRAVITY);
        if (sensor != null) sensors.registerListener(this, sensor, SensorManager.SENSOR_DELAY_GAME);
        sensorEpoch++;
        Sensor rotation = sensors.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR);
        if (rotation != null) sensors.registerListener(this, rotation, SensorManager.SENSOR_DELAY_GAME);
    }

    @Override
    protected void onPause() {
        sensors.unregisterListener(this);
        deviceRotation = null;
        gravity = null;
        super.onPause();
    }

    @Override
    public void onSensorChanged(SensorEvent event) {
        if (event.sensor.getType() == Sensor.TYPE_GRAVITY) {
            gravity = event.values.clone();
        } else if (event.sensor.getType() == Sensor.TYPE_GAME_ROTATION_VECTOR) {
            float[] matrix = new float[9];
            SensorManager.getRotationMatrixFromVector(matrix, event.values);
            // The activity is portrait. Rear camera axes are right, down, into the scene.
            for (int row = 0; row < 9; row += 3) {
                matrix[row + 1] = -matrix[row + 1];
                matrix[row + 2] = -matrix[row + 2];
            }
            deviceRotation = matrix;
            rotationTime = event.timestamp;
        }
    }

    @Override
    public void onAccuracyChanged(Sensor sensor, int accuracy) {}

    private static boolean local(Uri url) {
        return "https".equals(url.getScheme()) && HOST.equals(url.getHost()) && url.getPort() == -1;
    }

    private static WebResourceResponse missing() {
        return new WebResourceResponse("text/plain", "UTF-8", 404, "Not Found",
            Collections.emptyMap(), new ByteArrayInputStream(new byte[0]));
    }

    @Override
    public void onRequestPermissionsResult(int code, String[] permissions, int[] results) {
        super.onRequestPermissionsResult(code, permissions, results);
        if (code == CAMERA_PERMISSION && pendingCamera != null) {
            if (results.length > 0 && results[0] == PackageManager.PERMISSION_GRANTED) {
                pendingCamera.grant(new String[]{PermissionRequest.RESOURCE_VIDEO_CAPTURE});
            } else {
                pendingCamera.deny();
            }
            pendingCamera = null;
        }
    }

    @Override
    protected void onDestroy() {
        if (modelFile != null) modelFile.onReceiveValue(null);
        network.shutdownNow();
        web.removeJavascriptInterface("EmbodiedAndroid");
        web.destroy();
        super.onDestroy();
    }

    @Override
    protected void onActivityResult(int code, int result, Intent values) {
        super.onActivityResult(code, result, values);
        if (code == OPEN_MODEL && modelFile != null) {
            modelFile.onReceiveValue(WebChromeClient.FileChooserParams.parseResult(result, values));
            modelFile = null;
        }
    }

    public final class TaskBridge {
        @JavascriptInterface
        public void request(int id, String origin, String route, String payload) {
            network.execute(() -> send(id, origin, route, payload));
        }

        @JavascriptInterface
        public String cameraInfo() {
            float[] sample = gravity;
            float[] rotation = deviceRotation;
            if (SystemClock.elapsedRealtimeNanos() - rotationTime > 180_000_000L) rotation = null;
            return "{\"focalRatio\":" + focalRatio + ",\"sensorEpoch\":" + sensorEpoch +
                ",\"rotation\":" + Arrays.toString(rotation) + ",\"gravity\":" +
                (sample == null ? "null" : "["+sample[0]+","+(-sample[1])+","+(-sample[2])+"]") + "}";
        }
    }

    private HttpURLConnection configuredConnection(String origin, String route, int timeout) throws Exception {
        URI base = new URI(origin);
        if (base.getHost() == null || base.getUserInfo() != null ||
            !("http".equals(base.getScheme()) || "https".equals(base.getScheme()))) {
            throw new IOException("Invalid simulation origin");
        }
        HttpURLConnection connection = (HttpURLConnection) base.resolve(route).toURL().openConnection();
        connection.setInstanceFollowRedirects(false);
        connection.setConnectTimeout(2500);
        connection.setReadTimeout(timeout);
        return connection;
    }

    private WebResourceResponse simulationStream(String origin) {
        try {
            final HttpURLConnection connection = configuredConnection(origin, "/api/v1/video/sim.mjpg", 6000);
            if (connection.getResponseCode() != 200) {
                connection.disconnect();
                return missing();
            }
            return new WebResourceResponse("multipart/x-mixed-replace", null, 200, "OK",
                Collections.singletonMap("Content-Type", connection.getContentType()),
                new FilterInputStream(connection.getInputStream()) {
                    @Override
                    public void close() throws IOException {
                        try {super.close();} finally {connection.disconnect();}
                    }
                });
        } catch (Exception error) {
            return missing();
        }
    }

    private void send(int id, String origin, String route, String payload) {
        HttpURLConnection connection = null;
        int code = 0;
        String body = "";
        try {
            if (!route.matches("/api/v1/" +
                "(health|calibration|perception/health|model/convert|scene/(import|extract|mesh|drop/[A-Za-z0-9_-]{1,64})|robot/(mesh|pose|home)|sim/reset|" +
                "state/[A-Za-z0-9_-]{1,64}|tasks(/[A-Za-z0-9_-]{1,64}(/cancel)?)?|scans(/[a-f0-9]{32}(/(frame|mesh|finish|object))?)?)")
                || payload.length() > 11_000_000) {
                throw new IOException("Invalid simulation request");
            }
            int timeout = route.endsWith("/finish") ? 44000 : route.endsWith("/convert") ? 27000 : 3500;
            connection = configuredConnection(origin, route, timeout);
            if (!payload.isEmpty()) {
                connection.setRequestMethod("POST");
                connection.setDoOutput(true);
                connection.setRequestProperty("Content-Type", "application/json; charset=utf-8");
                try (OutputStream out = connection.getOutputStream()) {
                    out.write(payload.getBytes(StandardCharsets.UTF_8));
                }
            }
            code = connection.getResponseCode();
            try (InputStream in = code >= 400 ? connection.getErrorStream() : connection.getInputStream();
                 ByteArrayOutputStream out = new ByteArrayOutputStream()) {
                if (in != null) {
                    byte[] buffer = new byte[8192];
                    int size;
                    while ((size = in.read(buffer)) != -1) {
                        if (out.size() + size > 2_000_000) throw new IOException("Response too large");
                        out.write(buffer, 0, size);
                    }
                }
                body = new String(out.toByteArray(), StandardCharsets.UTF_8);
            }
        } catch (Exception error) {
            code = 0;
            body = "";
        } finally {
            if (connection != null && code == 0) connection.disconnect();
        }
        final String js = "window.embodiedNativeReply(" + id + "," + code + "," + JSONObject.quote(body) + ")";
        runOnUiThread(() -> { if (!isDestroyed()) web.evaluateJavascript(js, null); });
    }
}
