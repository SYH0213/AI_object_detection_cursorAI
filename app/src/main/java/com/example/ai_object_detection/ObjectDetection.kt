package com.example.ai_object_detection

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.FileUtil
import org.tensorflow.lite.support.image.ImageProcessor
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.support.image.ops.ResizeOp
import org.tensorflow.lite.support.tensorbuffer.TensorBuffer
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

data class Detection(
    val label: String,
    val confidence: Float,
    val boundingBox: RectF
)

class ObjectDetector(private val context: Context) {
    private var interpreter: Interpreter? = null
    private var imageProcessor: ImageProcessor? = null
    
    companion object {
        private const val INPUT_SIZE = 640
        private const val MODEL_FILE = "object_detection_model.tflite"
        private const val LABELS_FILE = "coco_labels.txt"
    }
    
    init {
        loadModel()
    }
    
    private fun loadModel() {
        try {
            // assets에서 직접 모델 로드 시도
            val assetFileDescriptor = context.assets.openFd(MODEL_FILE)
            val inputStream = context.assets.open(MODEL_FILE)
            
            // 임시 파일로 복사
            val tempFile = File(context.cacheDir, MODEL_FILE)
            tempFile.outputStream().use { outputStream ->
                inputStream.copyTo(outputStream)
            }
            inputStream.close()
            
            if (tempFile.exists()) {
                val options = Interpreter.Options()
                options.setNumThreads(4)
                interpreter = Interpreter(tempFile, options)
                
                // 모델 정보 출력
                println("모델 로딩 성공!")
                println("모델 파일 크기: ${tempFile.length()} bytes")
                println("입력 텐서 정보:")
                interpreter?.getInputTensor(0)?.let { tensor ->
                    println("입력 형태: ${tensor.shape().joinToString()}")
                }
                println("출력 텐서 정보:")
                interpreter?.getOutputTensor(0)?.let { tensor ->
                    println("출력 형태: ${tensor.shape().joinToString()}")
                }
            } else {
                // 모델이 없으면 더미 모드로 설정
                println("모델 파일을 찾을 수 없습니다. 더미 탐지 모드를 사용합니다.")
            }
        } catch (e: Exception) {
            e.printStackTrace()
            println("모델 로딩 실패: ${e.message}")
            println("더미 탐지 모드를 사용합니다.")
        }
    }
    
    fun detectObjects(bitmap: Bitmap): List<Detection> {
        return if (interpreter != null) {
            val detections = detectWithModel(bitmap)
            // 탐지 결과 필터링: 신뢰도가 높고 합리적인 크기의 객체만 반환
            filterDetections(detections, bitmap.width, bitmap.height)
        } else {
            emptyList()
        }
    }
    
    private fun filterDetections(detections: List<Detection>, imageWidth: Int, imageHeight: Int): List<Detection> {
        val filtered = detections.filter { detection ->
            val box = detection.boundingBox
            val boxWidth = box.width()
            val boxHeight = box.height()
            
            // 너무 작거나 너무 큰 객체 제외
            val minSize = minOf(imageWidth, imageHeight) * 0.05f // 최소 5%
            val maxSize = minOf(imageWidth, imageHeight) * 0.8f  // 최대 80%
            
            val isValidSize = boxWidth >= minSize && boxHeight >= minSize &&
                            boxWidth <= maxSize && boxHeight <= maxSize
            val hasHighConfidence = detection.confidence >= 0.7f
            
            if (!isValidSize) {
                println("필터링됨: ${detection.label} - 크기 문제 (${boxWidth.toInt()}x${boxHeight.toInt()})")
            }
            if (!hasHighConfidence) {
                println("필터링됨: ${detection.label} - 신뢰도 낮음 (${(detection.confidence * 100).toInt()}%)")
            }
            
            isValidSize && hasHighConfidence
        }
        
        println("원본 탐지: ${detections.size}개, 필터링 후: ${filtered.size}개")
        return filtered
    }

    private fun detectWithModel(bitmap: Bitmap): List<Detection> {
        val interpreter = interpreter ?: return emptyList()

        try {
            // 1. 입력 텐서 정보 확인
            val inputTensor = interpreter.getInputTensor(0)
            val inputShape = inputTensor.shape() // [1, height, width, 3]
            val inputDataType = inputTensor.dataType()
            
            val targetHeight = inputShape[1]
            val targetWidth = inputShape[2]

            // 2. 이미지 리사이즈
            val resizedBitmap = if (bitmap.width != targetWidth || bitmap.height != targetHeight) {
                Bitmap.createScaledBitmap(bitmap, targetWidth, targetHeight, true)
            } else {
                bitmap
            }

            // 3. ImageProcessor 생성 (정규화는 수동으로 처리)
            imageProcessor = ImageProcessor.Builder()
                .add(ResizeOp(targetHeight, targetWidth, ResizeOp.ResizeMethod.BILINEAR))
                .build()

            // 4. TensorImage 생성 및 전처리
            val tensorImage = TensorImage(inputDataType)
            tensorImage.load(resizedBitmap)
            val processedImage = imageProcessor?.process(tensorImage) ?: tensorImage

            // 5. 출력 텐서 정보 가져오기
            val outputTensor = interpreter.getOutputTensor(0)
            val outputShape = outputTensor.shape()

            // 6. 출력 텐서 준비
            val outputBuffer = TensorBuffer.createFixedSize(outputShape, org.tensorflow.lite.DataType.FLOAT32)

            // 7. 추론 실행
            interpreter.run(processedImage.buffer.rewind(), outputBuffer.buffer.rewind())

            // 8. 출력 파싱
            return when {
                outputShape.size == 3 && outputShape[2] == 6 -> {
                    parseYOLOv11Detections(outputBuffer.floatArray, bitmap.width, bitmap.height, outputShape[1])
                }
                outputShape.size == 3 && outputShape[2] == 85 -> {
                    parseYOLOv5Detections(outputBuffer.floatArray, bitmap.width, bitmap.height, outputShape[1])
                }
                outputShape.size == 3 && outputShape[1] == 84 && outputShape[2] == 8400 -> {
                    parseYOLOv11NewFormat(outputBuffer.floatArray, bitmap.width, bitmap.height)
                }
                outputShape.size == 2 -> {
                    parseYOLOv11Detections(outputBuffer.floatArray, bitmap.width, bitmap.height, outputShape[0])
                }
                outputShape.size == 1 -> {
                    parseYOLOv11Flattened(outputBuffer.floatArray, bitmap.width, bitmap.height)
                }
                else -> {
                    println("지원하지 않는 출력 형태: ${outputShape.joinToString()}")
                    emptyList()
                }
            }
        } catch (e: Exception) {
            e.printStackTrace()
            println("모델 추론 오류: ${e.message}")
            return emptyList()
        }
    }



    
    private fun parseYOLOv11Detections(outputs: FloatArray, imageWidth: Int, imageHeight: Int, numDetections: Int): List<Detection> {
        val detections = mutableListOf<Detection>()
        val confidenceThreshold = 0.7f // 신뢰도 임계값을 높임
        
        for (i in 0 until numDetections) {
            val baseIndex = i * 6
            
            if (baseIndex + 5 < outputs.size) {
                val x1 = outputs[baseIndex] * imageWidth
                val y1 = outputs[baseIndex + 1] * imageHeight
                val x2 = outputs[baseIndex + 2] * imageWidth
                val y2 = outputs[baseIndex + 3] * imageHeight
                val confidence = outputs[baseIndex + 4]
                val classId = outputs[baseIndex + 5].toInt()
                
                if (confidence > confidenceThreshold && classId >= 0 && classId < 80) {
                    val label = getLabel(classId)
                    val boundingBox = RectF(x1, y1, x2, y2)
                    detections.add(Detection(label, confidence, boundingBox))
                }
            }
        }
        
        return detections.sortedByDescending { it.confidence }
    }
    
    private fun parseYOLOv5Detections(outputs: FloatArray, imageWidth: Int, imageHeight: Int, numDetections: Int): List<Detection> {
        val detections = mutableListOf<Detection>()
        val confidenceThreshold = 0.7f // 신뢰도 임계값을 높임
        
        for (i in 0 until numDetections) {
            val baseIndex = i * 85
            
            if (baseIndex + 84 < outputs.size) {
                val confidence = outputs[baseIndex + 4]
                
                if (confidence > confidenceThreshold) {
                    val x = outputs[baseIndex]
                    val y = outputs[baseIndex + 1]
                    val width = outputs[baseIndex + 2]
                    val height = outputs[baseIndex + 3]
                    
                    // 바운딩 박스 좌표 계산
                    val left = (x - width / 2) * imageWidth / INPUT_SIZE
                    val top = (y - height / 2) * imageHeight / INPUT_SIZE
                    val right = (x + width / 2) * imageWidth / INPUT_SIZE
                    val bottom = (y + height / 2) * imageHeight / INPUT_SIZE
                    
                    // 클래스 확률 찾기
                    var maxClassProb = 0f
                    var maxClassIndex = 0
                    for (j in 5 until 85) {
                        val classProb = outputs[baseIndex + j]
                        if (classProb > maxClassProb) {
                            maxClassProb = classProb
                            maxClassIndex = j - 5
                        }
                    }
                    
                    val finalConfidence = confidence * maxClassProb
                    if (finalConfidence > confidenceThreshold) {
                        val label = getLabel(maxClassIndex)
                        val boundingBox = RectF(left, top, right, bottom)
                        detections.add(Detection(label, finalConfidence, boundingBox))
                    }
                }
            }
        }
        
        return detections.sortedByDescending { it.confidence }
    }
    
    private fun parseYOLOv11Flattened(outputs: FloatArray, imageWidth: Int, imageHeight: Int): List<Detection> {
        val detections = mutableListOf<Detection>()
        val confidenceThreshold = 0.7f // 신뢰도 임계값을 높임
        
        // 6개씩 그룹화하여 파싱
        for (i in 0 until outputs.size step 6) {
            if (i + 5 < outputs.size) {
                val x1 = outputs[i] * imageWidth
                val y1 = outputs[i + 1] * imageHeight
                val x2 = outputs[i + 2] * imageWidth
                val y2 = outputs[i + 3] * imageHeight
                val confidence = outputs[i + 4]
                val classId = outputs[i + 5].toInt()
                
                if (confidence > confidenceThreshold && classId >= 0 && classId < 80) {
                    val label = getLabel(classId)
                    val boundingBox = RectF(x1, y1, x2, y2)
                    detections.add(Detection(label, confidence, boundingBox))
                }
            }
        }
        
        return detections.sortedByDescending { it.confidence }
    }
    
    private fun parseYOLOv11NewFormat(outputs: FloatArray, imageWidth: Int, imageHeight: Int): List<Detection> {
        val detections = mutableListOf<Detection>()
        val confidenceThreshold = 0.7f // 신뢰도 임계값을 높임
        
        // [1, 84, 8400] 형태를 파싱
        // 84개의 탐지 후보 중에서 신뢰도가 높은 것들을 선택
        for (i in 0 until 84) {
            val baseIndex = i * 8400
            
            if (baseIndex + 8399 < outputs.size) {
                // 클래스 확률 중 최대값 찾기
                var maxConfidence = 0f
                var maxClassId = 0
                
                // 80개 클래스에 대한 확률 확인 (인덱스 4부터 83까지)
                for (classId in 0 until 80) {
                    val confidence = outputs[baseIndex + 4 + classId]
                    if (confidence > maxConfidence) {
                        maxConfidence = confidence
                        maxClassId = classId
                    }
                }
                
                if (maxConfidence > confidenceThreshold && maxClassId >= 0 && maxClassId < 80) {
                    // 바운딩 박스 좌표 (인덱스 0-3)
                    val x = outputs[baseIndex]
                    val y = outputs[baseIndex + 1]
                    val width = outputs[baseIndex + 2]
                    val height = outputs[baseIndex + 3]
                    
                    // 바운딩 박스 좌표 계산
                    val left = (x - width / 2) * imageWidth / INPUT_SIZE
                    val top = (y - height / 2) * imageHeight / INPUT_SIZE
                    val right = (x + width / 2) * imageWidth / INPUT_SIZE
                    val bottom = (y + height / 2) * imageHeight / INPUT_SIZE
                    
                    val label = getLabel(maxClassId)
                    val boundingBox = RectF(left, top, right, bottom)
                    detections.add(Detection(label, maxConfidence, boundingBox))
                }
            }
        }
        
        return detections.sortedByDescending { it.confidence }
    }
    
    private fun getLabel(classIndex: Int): String {
        return when (classIndex) {
            0 -> "person"
            1 -> "bicycle"
            2 -> "car"
            3 -> "motorcycle"
            4 -> "airplane"
            5 -> "bus"
            6 -> "train"
            7 -> "truck"
            8 -> "boat"
            9 -> "traffic light"
            10 -> "fire hydrant"
            11 -> "stop sign"
            12 -> "parking meter"
            13 -> "bench"
            14 -> "bird"
            15 -> "cat"
            16 -> "dog"
            17 -> "horse"
            18 -> "sheep"
            19 -> "cow"
            20 -> "elephant"
            21 -> "bear"
            22 -> "zebra"
            23 -> "giraffe"
            24 -> "backpack"
            25 -> "umbrella"
            26 -> "handbag"
            27 -> "tie"
            28 -> "suitcase"
            29 -> "frisbee"
            30 -> "skis"
            31 -> "snowboard"
            32 -> "sports ball"
            33 -> "kite"
            34 -> "baseball bat"
            35 -> "baseball glove"
            36 -> "skateboard"
            37 -> "surfboard"
            38 -> "tennis racket"
            39 -> "bottle"
            40 -> "wine glass"
            41 -> "cup"
            42 -> "fork"
            43 -> "knife"
            44 -> "spoon"
            45 -> "bowl"
            46 -> "banana"
            47 -> "apple"
            48 -> "sandwich"
            49 -> "orange"
            50 -> "broccoli"
            51 -> "carrot"
            52 -> "hot dog"
            53 -> "pizza"
            54 -> "donut"
            55 -> "cake"
            56 -> "chair"
            57 -> "couch"
            58 -> "potted plant"
            59 -> "bed"
            60 -> "dining table"
            61 -> "toilet"
            62 -> "tv"
            63 -> "laptop"
            64 -> "mouse"
            65 -> "remote"
            66 -> "keyboard"
            67 -> "cell phone"
            68 -> "microwave"
            69 -> "oven"
            70 -> "toaster"
            71 -> "sink"
            72 -> "refrigerator"
            73 -> "book"
            74 -> "clock"
            75 -> "vase"
            76 -> "scissors"
            77 -> "teddy bear"
            78 -> "hair drier"
            79 -> "toothbrush"
            else -> "unknown"
        }
    }
    
    fun close() {
        interpreter?.close()
    }
} 