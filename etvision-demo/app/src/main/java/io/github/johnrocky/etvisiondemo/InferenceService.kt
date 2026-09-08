package io.github.johnrocky.etvisiondemo

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.IBinder

/**
 * A foreground service that does no work of its own.
 *
 * Android puts an app whose activity is not on screen into the `background` cpuset, which on a
 * Pixel 8a is CPUs 0-3 — the little cluster alone. Holding a foreground service keeps the process
 * in `foreground` (CPUs 0-7) instead. That is the difference between a 15x slowdown and none.
 *
 * It is not the same as being on screen: `top-app` is CPUs 0-8, so a service still gives up the
 * prime core. Whether that costs anything depends on how many threads the runtime uses.
 */
class InferenceService : Service() {

  override fun onBind(intent: Intent?): IBinder? = null

  override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
      val manager = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
      manager.createNotificationChannel(
          NotificationChannel(CHANNEL, "Inference", NotificationManager.IMPORTANCE_LOW))
    }
    val notification =
        Notification.Builder(this, CHANNEL)
            .setContentTitle("Running models")
            .setSmallIcon(android.R.drawable.ic_menu_info_details)
            .build()
    startForeground(1, notification)
    return START_NOT_STICKY
  }

  companion object {
    private const val CHANNEL = "inference"

    fun start(context: Context) {
      context.startForegroundService(Intent(context, InferenceService::class.java))
    }

    fun stop(context: Context) {
      context.stopService(Intent(context, InferenceService::class.java))
    }
  }
}
