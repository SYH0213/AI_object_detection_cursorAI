package com.example.ai_object_detection

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.RectF
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.platform.LocalContext
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import kotlinx.coroutines.launch
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import kotlinx.coroutines.Dispatchers
import java.util.concurrent.Executors

@Composable
fun CameraScreen(
    hasPermission: Boolean = false,
    onRequestPermission: () -> Unit = {}
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    
    var detections by remember { mutableStateOf<List<Detection>>(emptyList()) }
    var isDetecting by remember { mutableStateOf(false) }
    var detectionCount by remember { mutableStateOf(0) }
    var zoomLevel by remember { mutableStateOf(1f) }
    var fps by remember { mutableStateOf(0f) }
    var lastFrameTime by remember { mutableStateOf(System.currentTimeMillis()) }
    val scope = rememberCoroutineScope()
    
    val objectDetector = remember { ObjectDetector(context) }
    
    DisposableEffect(Unit) {
        onDispose {
            objectDetector.close()
        }
    }
    
    if (hasPermission) {
        Box(modifier = Modifier.fillMaxSize()) {
            CameraPreview(
                onFrameAnalyzed = { bitmap ->
                    // FPS calculation
                    val currentTime = System.currentTimeMillis()
                    val deltaTime = currentTime - lastFrameTime
                    if (deltaTime > 0) {
                        fps = 1000f / deltaTime
                    }
                    lastFrameTime = currentTime
                    
                    // Frame skip logic: run inference every 0.5 seconds
                    if (!isDetecting) {
                        isDetecting = true
                        detectionCount++
                        scope.launch {
                            try {
                                // Run inference on background thread
                                val newDetections = withContext(Dispatchers.Default) {
                                    objectDetector.detectObjects(bitmap)
                                }
                                
                                // Update UI on main thread
                                withContext(Dispatchers.Main) {
                                    // 테스트용 더미 탐지 추가 (박스가 보이는지 확인용)
                                    val testDetections = if (newDetections.isEmpty()) {
                                        listOf(
                                            Detection(
                                                label = "TEST",
                                                confidence = 0.95f,
                                                boundingBox = RectF(100f, 100f, 300f, 300f)
                                            )
                                        )
                                    } else {
                                        newDetections
                                    }
                                    
                                    detections = testDetections
                                    println("UI 업데이트: ${testDetections.size}개 탐지")
                                    testDetections.forEach { detection ->
                                        println("탐지: ${detection.label} (${(detection.confidence * 100).toInt()}%) - 박스: (${detection.boundingBox.left.toInt()}, ${detection.boundingBox.top.toInt()}, ${detection.boundingBox.right.toInt()}, ${detection.boundingBox.bottom.toInt()})")
                                    }
                                }
                            } catch (e: Exception) {
                                e.printStackTrace()
                                println("탐지 오류: ${e.message}")
                            } finally {
                                // Wait 0.5 seconds before next inference
                                delay(500)
                                isDetecting = false
                            }
                        }
                    }
                },
                zoomLevel = zoomLevel
            )
            
            // Detection boxes overlay
            DetectionOverlay(detections = detections)
            
            // Detection info
            if (detections.isNotEmpty()) {
                Card(
                    modifier = Modifier
                        .padding(16.dp)
                        .align(Alignment.TopEnd),
                    colors = CardDefaults.cardColors(
                        containerColor = MaterialTheme.colorScheme.surface.copy(alpha = 0.8f)
                    )
                ) {
                    Column(modifier = Modifier.padding(8.dp)) {
                        Text(
                            text = "탐지된 객체:",
                            style = MaterialTheme.typography.titleSmall
                        )
                        detections.take(3).forEach { detection ->
                            Text(
                                text = "${detection.label} (${(detection.confidence * 100).toInt()}%)",
                                style = MaterialTheme.typography.bodySmall
                            )
                        }
                        if (detections.size > 3) {
                            Text(
                                text = "... 외 ${detections.size - 3}개",
                                style = MaterialTheme.typography.bodySmall,
                                color = Color.Gray
                            )
                        }
                    }
                }
            } else {
                // 탐지된 객체가 없을 때도 정보 표시
                Card(
                    modifier = Modifier
                        .padding(16.dp)
                        .align(Alignment.TopEnd),
                    colors = CardDefaults.cardColors(
                        containerColor = MaterialTheme.colorScheme.surface.copy(alpha = 0.8f)
                    )
                ) {
                    Column(modifier = Modifier.padding(8.dp)) {
                        Text(
                            text = "탐지 상태:",
                            style = MaterialTheme.typography.titleSmall
                        )
                        Text(
                            text = "객체 없음",
                            style = MaterialTheme.typography.bodySmall,
                            color = Color.Gray
                        )
                    }
                }
            }
            
            // Status indicator
            Card(
                modifier = Modifier
                    .padding(16.dp)
                    .align(Alignment.TopStart),
                colors = CardDefaults.cardColors(
                    containerColor = MaterialTheme.colorScheme.surface.copy(alpha = 0.8f)
                )
            ) {
                Column(modifier = Modifier.padding(8.dp)) {
                    Text(
                        text = if (isDetecting) "탐지 중..." else "대기 중",
                        style = MaterialTheme.typography.bodyMedium,
                        color = if (isDetecting) Color.Red else Color.Gray
                    )
                    Text(
                        text = "프레임 처리: $detectionCount",
                        style = MaterialTheme.typography.bodySmall,
                        color = Color.Gray
                    )
                    Text(
                        text = "탐지된 객체: ${detections.size}개",
                        style = MaterialTheme.typography.bodySmall,
                        color = Color.Gray
                    )
                    Text(
                        text = "FPS: ${String.format("%.1f", fps)}",
                        style = MaterialTheme.typography.bodySmall,
                        color = Color.Gray
                    )
                }
            }
            
            // Zoom controls
            Card(
                modifier = Modifier
                    .padding(16.dp)
                    .align(Alignment.BottomEnd),
                colors = CardDefaults.cardColors(
                    containerColor = MaterialTheme.colorScheme.surface.copy(alpha = 0.8f)
                )
            ) {
                Column(modifier = Modifier.padding(8.dp)) {
                    Text(
                        text = "줌: ${String.format("%.1fx", zoomLevel)}",
                        style = MaterialTheme.typography.bodySmall
                    )
                    Row(
                        modifier = Modifier.padding(top = 4.dp),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Button(
                            onClick = { 
                                if (zoomLevel > 0.5f) zoomLevel -= 0.5f 
                            },
                            modifier = Modifier.size(40.dp)
                        ) {
                            Text("-")
                        }
                        Button(
                            onClick = { 
                                if (zoomLevel < 3f) zoomLevel += 0.5f 
                            },
                            modifier = Modifier.size(40.dp)
                        ) {
                            Text("+")
                        }
                    }
                }
            }
        }
    } else {
        PermissionRequest(
            onRequestPermission = onRequestPermission
        )
    }
}

@Composable
fun CameraPreview(
    onFrameAnalyzed: (Bitmap) -> Unit,
    zoomLevel: Float
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val cameraProviderFuture = remember { ProcessCameraProvider.getInstance(context) }
    val cameraExecutor = remember { Executors.newSingleThreadExecutor() }
    
    DisposableEffect(Unit) {
        onDispose {
            cameraExecutor.shutdown()
        }
    }
    
    AndroidView(
        factory = { ctx ->
            PreviewView(ctx).apply {
                implementationMode = PreviewView.ImplementationMode.COMPATIBLE
                scaleType = PreviewView.ScaleType.FILL_CENTER
            }
        },
        modifier = Modifier.fillMaxSize(),
        update = { previewView ->
            cameraProviderFuture.addListener({
                val cameraProvider = cameraProviderFuture.get()
                
                val preview = Preview.Builder()
                    .build()
                    .also {
                        it.setSurfaceProvider(previewView.surfaceProvider)
                    }
                
                val imageAnalyzer = ImageAnalysis.Builder()
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()
                    .also {
                        it.setAnalyzer(cameraExecutor) { imageProxy ->
                            try {
                                val bitmap = imageProxy.toBitmap()
                                // 메모리 절약을 위해 비트맵 크기 조정
                                val resizedBitmap = if (bitmap.width > 640 || bitmap.height > 640) {
                                    Bitmap.createScaledBitmap(bitmap, 640, 480, true)
                                } else {
                                    bitmap
                                }
                                onFrameAnalyzed(resizedBitmap)
                                if (resizedBitmap != bitmap) {
                                    resizedBitmap.recycle()
                                }
                            } catch (e: Exception) {
                                e.printStackTrace()
                            } finally {
                                imageProxy.close()
                            }
                        }
                    }
                
                try {
                    cameraProvider.unbindAll()
                    val camera = cameraProvider.bindToLifecycle(
                        lifecycleOwner,
                        CameraSelector.Builder()
                            .requireLensFacing(CameraSelector.LENS_FACING_BACK)
                            .build(),
                        preview,
                        imageAnalyzer
                    )
                    
                    // 줌 기능 설정
                    camera.cameraControl.setZoomRatio(zoomLevel)
                    
                } catch (e: Exception) {
                    e.printStackTrace()
                }
            }, ContextCompat.getMainExecutor(context))
        }
    )
}

@Composable
fun DetectionOverlay(detections: List<Detection>) {
    Canvas(
        modifier = Modifier
            .fillMaxSize()
            .clipToBounds()
    ) {
        detections.forEach { detection ->
            val rect = detection.boundingBox
            
            // 바운딩 박스 그리기 (더 두껍고 선명하게)
            drawRect(
                color = Color.Yellow,
                topLeft = Offset(rect.left, rect.top),
                size = Size(rect.width(), rect.height()),
                style = Stroke(width = 8f)
            )
            
            // 내부 박스도 그리기 (더 선명하게)
            drawRect(
                color = Color.Red,
                topLeft = Offset(rect.left + 2f, rect.top + 2f),
                size = Size(rect.width() - 4f, rect.height() - 4f),
                style = Stroke(width = 4f)
            )
            
            // 라벨 텍스트 배경
            drawRect(
                color = Color.Black.copy(alpha = 0.8f),
                topLeft = Offset(rect.left, rect.top - 30f),
                size = Size(rect.width(), 30f)
            )
            
            // 라벨 텍스트 그리기 (간단한 방법)
            drawIntoCanvas { canvas ->
                val label = "${detection.label} (${(detection.confidence * 100).toInt()}%)"
                val paint = android.graphics.Paint().apply {
                    color = android.graphics.Color.WHITE
                    textSize = 30f
                    isAntiAlias = true
                }
                
                canvas.nativeCanvas.drawText(
                    label,
                    rect.left + 10f,
                    rect.top - 15f,
                    paint
                )
            }
        }
    }
}

@Composable
fun PermissionRequest(
    onRequestPermission: () -> Unit
) {
    val context = LocalContext.current
    
    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(16.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center
    ) {
        Text(
            text = "카메라 권한 필요",
            style = MaterialTheme.typography.headlineMedium
        )
        Spacer(modifier = Modifier.height(16.dp))
        Text(
            text = "객체 탐지를 위해 카메라 권한이 필요합니다.",
            style = MaterialTheme.typography.bodyMedium,
            textAlign = androidx.compose.ui.text.style.TextAlign.Center
        )
        Spacer(modifier = Modifier.height(8.dp))
        Text(
            text = "권한이 거부된 경우 설정에서 수동으로 허용해 주세요.",
            style = MaterialTheme.typography.bodySmall,
            color = Color.Gray,
            textAlign = androidx.compose.ui.text.style.TextAlign.Center
        )
        Spacer(modifier = Modifier.height(24.dp))
        Row(
            horizontalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            Button(onClick = onRequestPermission) {
                Text("권한 요청")
            }
            Button(
                onClick = {
                    val intent = android.content.Intent(android.provider.Settings.ACTION_APPLICATION_DETAILS_SETTINGS).apply {
                        data = android.net.Uri.fromParts("package", context.packageName, null)
                    }
                    context.startActivity(intent)
                }
            ) {
                Text("설정으로 이동")
            }
        }
    }
}

private fun ImageProxy.toBitmap(): Bitmap {
    try {
        val buffer = planes[0].buffer
        buffer.rewind()
        
        // RGBA_8888 형식의 raw 데이터를 Bitmap으로 변환
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        bitmap.copyPixelsFromBuffer(buffer)
        return bitmap
    } catch (e: Exception) {
        e.printStackTrace()
        // 오류 시 더미 비트맵 반환
        return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
    }
} 