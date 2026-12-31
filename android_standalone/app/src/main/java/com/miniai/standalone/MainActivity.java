package com.miniai.standalone;

import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.webkit.WebChromeClient;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import androidx.appcompat.app.AppCompatActivity;
import com.chaquo.python.PyObject;
import com.chaquo.python.Python;
import com.chaquo.python.android.AndroidPlatform;
import java.net.HttpURLConnection;
import java.net.URL;

public class MainActivity extends AppCompatActivity {
    private WebView webView;
    private static boolean serverStarted = false;
    private final Handler mainHandler = new Handler(Looper.getMainLooper());

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        webView = new WebView(this);
        setContentView(webView);

        WebSettings settings = webView.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setDatabaseEnabled(true);
        settings.setMixedContentMode(WebSettings.MIXED_CONTENT_ALWAYS_ALLOW);

        webView.setWebViewClient(new WebViewClient());
        webView.setWebChromeClient(new WebChromeClient());

        showMessage("Đang khởi động Mini AI server... (lần đầu có thể mất 5–15 giây)");

        new Thread(() -> {
            try {
                if (!Python.isStarted()) {
                    Python.start(new AndroidPlatform(getApplicationContext()));
                }
                Python py = Python.getInstance();
                PyObject boot = py.getModule("android_boot");
                if (!serverStarted) {
                    serverStarted = true;
                    boot.callAttr("start_server");
                }

                // Poll localhost:8000 until the server is actually listening
                boolean ready = false;
                for (int i = 0; i < 60; i++) {
                    String err = boot.callAttr("get_error").toString();
                    if (!err.isEmpty()) {
                        showMessage("Lỗi khởi động Python:<br><pre style='text-align:left;font-size:12px;overflow:auto;padding:12px'>" + escapeHtml(err) + "</pre>");
                        return;
                    }
                    try {
                        HttpURLConnection conn = (HttpURLConnection) new URL("http://127.0.0.1:8000/api/status").openConnection();
                        conn.setConnectTimeout(500);
                        conn.setReadTimeout(500);
                        int code = conn.getResponseCode();
                        conn.disconnect();
                        if (code == 200) {
                            ready = true;
                            break;
                        }
                    } catch (Exception ignored) {
                    }
                    Thread.sleep(500);
                }

                if (ready) {
                    mainHandler.post(() -> webView.loadUrl("http://127.0.0.1:8000"));
                } else {
                    String err = boot.callAttr("get_error").toString();
                    showMessage("Server chưa phản hồi sau 30 giây.<br><pre style='text-align:left;font-size:12px'>" + escapeHtml(err) + "</pre>");
                }
            } catch (Exception e) {
                showMessage("Lỗi khởi tạo Android/Python:<br><pre style='text-align:left;font-size:12px'>" + escapeHtml(e.toString()) + "</pre>");
            }
        }).start();
    }

    private void showMessage(String html) {
        mainHandler.post(() -> webView.loadData(
                "<html><body style='background:#111;color:#eee;font-family:sans-serif;text-align:center;padding:24px;padding-top:20vh'>" + html + "</body></html>",
                "text/html; charset=UTF-8",
                "UTF-8"
        ));
    }

    private String escapeHtml(String s) {
        if (s == null) return "";
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;");
    }

    @Override
    public void onBackPressed() {
        if (webView.canGoBack()) {
            webView.goBack();
        } else {
            super.onBackPressed();
        }
    }
}
