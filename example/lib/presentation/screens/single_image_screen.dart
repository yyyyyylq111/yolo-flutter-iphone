// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

import 'dart:io';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:package_info_plus/package_info_plus.dart';
import 'package:path_provider/path_provider.dart';
import 'package:share_plus/share_plus.dart';

import 'package:ultralytics_yolo_example/services/local_inference_service.dart';

class SingleImageScreen extends StatefulWidget {
  const SingleImageScreen({super.key});

  @override
  State<SingleImageScreen> createState() => _SingleImageScreenState();
}

class _SingleImageScreenState extends State<SingleImageScreen> {
  final _picker = ImagePicker();
  late final LocalInferenceService _localService;

  List<Map<String, dynamic>> _detections = const [];
  Uint8List? _imageBytes;
  Uint8List? _annotatedImage;
  bool _isModelReady = false;
  bool _isInferring = false;
  bool _isExporting = false;
  String? _versionLabel;
  String? _lastImageId;
  double? _lastLatencyMs;
  int? _lastImageWidth;
  int? _lastImageHeight;
  double? _lastEndToEndMs;
  double? _lastAnnotationMs;
  double? _lastPreprocessingMs;
  int _targetLongEdge = 640;

  @override
  void initState() {
    super.initState();
    _localService = LocalInferenceService(
      modelPath: 'yolo26n',
      deviceId: 'iphone15', // Set this to the actual test-device label.
      network: 'unknown', // Set this in the experiment protocol if known.
    );
    _loadVersion();
    _initializeYOLO();
  }

  Future<void> _loadVersion() async {
    try {
      final info = await PackageInfo.fromPlatform();
      if (!mounted) return;
      setState(() => _versionLabel = 'v${info.version} (${info.buildNumber})');
    } catch (error) {
      debugPrint('Could not read app version: $error');
    }
  }

  Future<void> _initializeYOLO() async {
    try {
      await _localService.initialize();
      if (mounted) setState(() => _isModelReady = true);
    } catch (error) {
      if (mounted) _showSnackBar('Error loading model: $error');
    }
  }


  /// Renders the detection boxes and labels into a real PNG image.
  /// Uses normalized coordinates when available so boxes stay aligned with
  /// the decoded image dimensions.
  Future<Uint8List> _renderAnnotatedImage(
    Uint8List sourceBytes,
    List<Map<String, dynamic>> detections,
  ) async {
    final codec = await ui.instantiateImageCodec(sourceBytes);
    final frame = await codec.getNextFrame();
    final sourceImage = frame.image;

    try {
      final width = sourceImage.width;
      final height = sourceImage.height;
      final recorder = ui.PictureRecorder();
      final canvas = Canvas(
        recorder,
        Rect.fromLTWH(0, 0, width.toDouble(), height.toDouble()),
      );

      canvas.drawImage(
        sourceImage,
        Offset.zero,
        Paint()..filterQuality = FilterQuality.high,
      );

      final boxPaint = Paint()
        ..color = const Color(0xFF00E676)
        ..style = PaintingStyle.stroke
        ..strokeWidth = (width < height ? width : height) * 0.006;

      final labelBackgroundPaint = Paint()
        ..color = const Color(0xDD00A85A)
        ..style = PaintingStyle.fill;

      final strokeWidth = boxPaint.strokeWidth.clamp(2.0, 6.0).toDouble();

      for (final detection in detections) {
        final coordinates = _detectionRect(detection, width, height);
        if (coordinates == null) continue;

        final rect = coordinates;
        canvas.drawRect(rect, boxPaint);

        final className = (detection['class_name'] ??
                detection['className'] ??
                detection['label'] ??
                detection['name'] ??
                detection['class'] ??
                'object')
            .toString();
        final confidenceValue = detection['confidence'] ??
            detection['conf'] ??
            detection['score'];
        final confidence = confidenceValue is num
            ? '${(confidenceValue * 100).toStringAsFixed(1)}%'
            : '';
        final label = confidence.isEmpty
            ? className
            : '$className $confidence';

        final textPainter = TextPainter(
          text: TextSpan(
            text: label,
            style: TextStyle(
              color: const Color(0xFFFFFFFF),
              fontSize: (width * 0.025).clamp(12.0, 22.0).toDouble(),
              fontWeight: FontWeight.w600,
            ),
          ),
          textDirection: TextDirection.ltr,
          maxLines: 1,
        )..layout(maxWidth: width.toDouble());

        final horizontalPadding = strokeWidth * 1.5;
        final verticalPadding = strokeWidth;
        final labelWidth = textPainter.width + horizontalPadding * 2;
        final labelHeight = textPainter.height + verticalPadding * 2;
        final labelLeft = rect.left
            .clamp(
              0.0,
              (width - labelWidth).clamp(0.0, width.toDouble()),
            )
            .toDouble();
        final labelTop = (rect.top - labelHeight)
            .clamp(
              0.0,
              (height - labelHeight).clamp(0.0, height.toDouble()),
            )
            .toDouble();

        canvas.drawRRect(
          RRect.fromRectAndRadius(
            Rect.fromLTWH(labelLeft, labelTop, labelWidth, labelHeight),
            const Radius.circular(3),
          ),
          labelBackgroundPaint,
        );
        textPainter.paint(
          canvas,
          Offset(labelLeft + horizontalPadding, labelTop + verticalPadding),
        );
      }

      final picture = recorder.endRecording();
      final renderedImage = await picture.toImage(width, height);
      try {
        final byteData = await renderedImage.toByteData(
          format: ui.ImageByteFormat.png,
        );
        if (byteData == null) {
          throw StateError('Could not encode annotated image as PNG.');
        }
        return byteData.buffer.asUint8List(
          byteData.offsetInBytes,
          byteData.lengthInBytes,
        );
      } finally {
        renderedImage.dispose();
        picture.dispose();
      }
    } finally {
      sourceImage.dispose();
      codec.dispose();
    }
  }

  Rect? _detectionRect(
    Map<String, dynamic> detection,
    int imageWidth,
    int imageHeight,
  ) {
    final normalized = detection['normalizedBox'];
    if (normalized is List && normalized.length >= 4) {
      final values = normalized.take(4).map(_asNum).toList();
      if (values.every((value) => value != null)) {
        return _rectFromValues(
          values.cast<num>(),
          imageWidth,
          imageHeight,
          normalized: true,
        );
      }
    }

    // Check all supported box keys. Some plugin versions return a List,
    // while others return a Map; do not assume one representation.
    final candidates = <dynamic>[
      detection['bbox'],
      detection['boundingBox'],
      detection['bounding_box'],
      detection['box'],
    ];
    for (final rawBox in candidates) {
      if (rawBox is List && rawBox.length >= 4) {
        final values = rawBox.take(4).map(_asNum).toList();
        if (values.every((value) => value != null)) {
          final numbers = values.cast<num>();
          final looksNormalized = numbers.every(
            (value) => value >= 0 && value <= 1,
          );
          final rect = _rectFromValues(
            numbers,
            imageWidth,
            imageHeight,
            normalized: looksNormalized,
          );
          if (rect != null) return rect;
        }
      } else if (rawBox is Map) {
        final left = _asNum(rawBox['left'] ?? rawBox['x1'] ?? rawBox['x_min']);
        final top = _asNum(rawBox['top'] ?? rawBox['y1'] ?? rawBox['y_min']);
        final right = _asNum(rawBox['right'] ?? rawBox['x2'] ?? rawBox['x_max']);
        final bottom =
            _asNum(rawBox['bottom'] ?? rawBox['y2'] ?? rawBox['y_max']);

        if (left != null && top != null && right != null && bottom != null) {
          final values = [left, top, right, bottom];
          final looksNormalized = values.every(
            (value) => value >= 0 && value <= 1,
          );
          final rect = _rectFromValues(
            values,
            imageWidth,
            imageHeight,
            normalized: looksNormalized,
          );
          if (rect != null) return rect;
        }

        // Also support center/size or top-left/size box formats.
        final x = _asNum(rawBox['x'] ?? rawBox['cx']);
        final y = _asNum(rawBox['y'] ?? rawBox['cy']);
        final boxWidth = _asNum(rawBox['width'] ?? rawBox['w']);
        final boxHeight = _asNum(rawBox['height'] ?? rawBox['h']);
        if (x != null && y != null && boxWidth != null && boxHeight != null) {
          final isCenter = rawBox.containsKey('cx') || rawBox.containsKey('cy');
          final x1 = isCenter ? x - boxWidth / 2 : x;
          final y1 = isCenter ? y - boxHeight / 2 : y;
          final values = [x1, y1, x1 + boxWidth, y1 + boxHeight];
          final looksNormalized = values.every(
            (value) => value >= 0 && value <= 1,
          );
          final rect = _rectFromValues(
            values,
            imageWidth,
            imageHeight,
            normalized: looksNormalized,
          );
          if (rect != null) return rect;
        }
      }
    }
    return null;
  }

  Rect? _rectFromValues(
    List<num> values,
    int imageWidth,
    int imageHeight, {
    required bool normalized,
  }) {
    final scaleX = normalized ? imageWidth.toDouble() : 1.0;
    final scaleY = normalized ? imageHeight.toDouble() : 1.0;
    return _clampedRect(
      values[0].toDouble() * scaleX,
      values[1].toDouble() * scaleY,
      values[2].toDouble() * scaleX,
      values[3].toDouble() * scaleY,
      imageWidth,
      imageHeight,
    );
  }

  num? _asNum(dynamic value) {
    if (value is num) return value;
    if (value is String) return num.tryParse(value);
    return null;
  }

  Rect? _clampedRect(
    double left,
    double top,
    double right,
    double bottom,
    int imageWidth,
    int imageHeight,
  ) {
    final x1 = left.clamp(0.0, imageWidth.toDouble()).toDouble();
    final y1 = top.clamp(0.0, imageHeight.toDouble()).toDouble();
    final x2 = right.clamp(0.0, imageWidth.toDouble()).toDouble();
    final y2 = bottom.clamp(0.0, imageHeight.toDouble()).toDouble();
    if (x2 <= x1 || y2 <= y1) return null;
    return Rect.fromLTRB(x1, y1, x2, y2);
  }

  Future<({int width, int height})> _readImageDimensions(
    Uint8List bytes,
  ) async {
    final codec = await ui.instantiateImageCodec(bytes);
    try {
      final frame = await codec.getNextFrame();
      final dimensions = (width: frame.image.width, height: frame.image.height);
      frame.image.dispose();
      return dimensions;
    } finally {
      codec.dispose();
    }
  }

  /// Resize the same source image while preserving its aspect ratio.
  /// The YOLO26n model, task and thresholds remain unchanged for every run.
  Future<({Uint8List bytes, int width, int height, double elapsedMs})>
      _prepareInputImage(Uint8List sourceBytes, int targetLongEdge) async {
    final watch = Stopwatch()..start();
    final codec = await ui.instantiateImageCodec(sourceBytes);
    final frame = await codec.getNextFrame();
    final source = frame.image;
    try {
      final longestSide = source.width > source.height
          ? source.width
          : source.height;
      final scale = targetLongEdge / longestSide;
      final width = (source.width * scale).round().clamp(1, targetLongEdge).toInt();
      final height = (source.height * scale).round().clamp(1, targetLongEdge).toInt();
      final recorder = ui.PictureRecorder();
      final canvas = Canvas(
        recorder,
        Rect.fromLTWH(0, 0, width.toDouble(), height.toDouble()),
      );
      canvas.drawImageRect(
        source,
        Rect.fromLTWH(0, 0, source.width.toDouble(), source.height.toDouble()),
        Rect.fromLTWH(0, 0, width.toDouble(), height.toDouble()),
        Paint()..filterQuality = FilterQuality.high,
      );
      final picture = recorder.endRecording();
      final resized = await picture.toImage(width, height);
      try {
        final data = await resized.toByteData(format: ui.ImageByteFormat.png);
        if (data == null) {
          throw StateError('Could not encode resized input image.');
        }
        watch.stop();
        return (
          bytes: data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes),
          width: width,
          height: height,
          elapsedMs: watch.elapsedMicroseconds / 1000.0,
        );
      } finally {
        resized.dispose();
        picture.dispose();
      }
    } finally {
      source.dispose();
      codec.dispose();
    }
  }

  Future<void> _pickAndPredict() async {
    if (!_isModelReady || _isInferring || _isExporting) return;

    try {
      final file = await _picker.pickImage(source: ImageSource.gallery);
      if (file == null || !mounted) return;

      final endToEndWatch = Stopwatch()..start();
      final bytes = await file.readAsBytes();
      final dimensions = await _readImageDimensions(bytes);
      final prepared = await _prepareInputImage(bytes, _targetLongEdge);
      final imageId = '${_imageIdFromFile(file)}_input${_targetLongEdge}';

      setState(() {
        _isInferring = true;
        _imageBytes = bytes;
        _annotatedImage = null;
        _detections = const [];
        _lastImageId = imageId;
        _lastLatencyMs = null;
        _lastEndToEndMs = null;
        _lastAnnotationMs = null;
        _lastImageWidth = dimensions.width;
        _lastImageHeight = prepared.height;
        _lastPreprocessingMs = prepared.elapsedMs;
      });

      final output = await _localService.inferLocal(
        imageId: imageId,
        imageBytes: prepared.bytes,
        preprocessingMs: prepared.elapsedMs,
        sourceWidth: dimensions.width,
        sourceHeight: dimensions.height,
        inputWidth: prepared.width,
        inputHeight: prepared.height,
        targetLongEdge: _targetLongEdge,
      );

      if (!mounted) return;
      // The service has already normalized each detection map. Keep these
      // maps directly instead of calling YOLOResult.fromMap(), whose plugin
      // parser can fail when a bounding-box field is represented as a List.
      final detections = output.detections;

      // Render the annotation locally from the original pixels and the
      // returned boxes. This guarantees the exported image contains boxes
      // even when the native YOLO plugin does not return annotatedImage.
      final annotationWatch = Stopwatch()..start();
      final annotatedImage = await _renderAnnotatedImage(
        prepared.bytes,
        output.detections,
      );
      annotationWatch.stop();
      endToEndWatch.stop();
      final annotationMs = annotationWatch.elapsedMicroseconds / 1000.0;
      final endToEndMs = endToEndWatch.elapsedMicroseconds / 1000.0;
      _localService.completeRunMetrics(
        requestId: output.requestId,
        endToEndMs: endToEndMs,
        imageWidth: prepared.width,
        imageHeight: prepared.height,
        annotationMs: annotationMs,
        imageFormat: file.name.contains('.')
            ? file.name.split('.').last.toLowerCase()
            : 'unknown',
      );

      if (!mounted) return;
      setState(() {
        _detections = detections;
        _annotatedImage = annotatedImage;
        _lastLatencyMs = output.latencyMs;
        _lastEndToEndMs = endToEndMs;
        _lastAnnotationMs = annotationMs;
        _lastPreprocessingMs = prepared.elapsedMs;
        _isInferring = false;
      });
    } catch (error) {
      if (!mounted) return;
      setState(() => _isInferring = false);
      _showSnackBar('Inference failed: $error');
    }
  }

  String _imageIdFromFile(XFile file) {
    final name = file.name;
    final dot = name.lastIndexOf('.');
    final stem = dot > 0 ? name.substring(0, dot) : name;
    return stem.isEmpty
        ? 'img_${DateTime.now().millisecondsSinceEpoch}'
        : stem;
  }

  String _mimeType(String extension) {
    switch (extension) {
      case 'png':
        return 'image/png';
      case 'webp':
        return 'image/webp';
      case 'heic':
        return 'image/heic';
      default:
        return 'image/jpeg';
    }
  }

  Future<void> _exportResults() async {
    if (_isInferring || _isExporting) return;
    if (_localService.recordedRunCount == 0) {
      _showSnackBar('No inference records to export yet.');
      return;
    }
    if (_imageBytes == null || _lastImageId == null) {
      _showSnackBar('Run an image inference before exporting.');
      return;
    }
    if (_annotatedImage == null) {
      _showSnackBar('标注图片尚未生成，请重新运行图片检测后再导出。');
      return;
    }

    setState(() => _isExporting = true);

    try {
      // Write the CSV and JSON records first.
      final resultFiles = await _localService.exportResults();

      // Export only the rendered, annotated PNG. Never silently substitute
      // the original unannotated photo.
      final imageBytes = _annotatedImage!;
      const imageExtension = 'png';

      final tempDir = await getTemporaryDirectory();
      final safeImageId = _lastImageId!.replaceAll(
        RegExp(r'[^a-zA-Z0-9_-]'),
        '_',
      );
      final imageFile = File(
        '${tempDir.path}/yolo_${safeImageId}_${DateTime.now().millisecondsSinceEpoch}.$imageExtension',
      );
      await imageFile.writeAsBytes(imageBytes, flush: true);

      final renderObject = context.findRenderObject();
      Rect? shareOrigin;
      if (renderObject is RenderBox && renderObject.hasSize) {
        shareOrigin = renderObject.localToGlobal(Offset.zero) & renderObject.size;
      }

      final shareResult = await SharePlus.instance.share(
        ShareParams(
          files: [
            XFile(resultFiles.csv.path, mimeType: 'text/csv'),
            XFile(resultFiles.json.path, mimeType: 'application/json'),
            XFile(imageFile.path, mimeType: _mimeType(imageExtension)),
          ],
          text: 'YOLO inference export: CSV results, JSON detections, and annotated image.',
          subject: 'YOLO inference results',
          sharePositionOrigin: shareOrigin,
        ),
      );

      if (!mounted) return;
      if (shareResult.status == ShareResultStatus.unavailable) {
        _showSnackBar('iOS 分享面板不可用，请检查系统分享功能。');
      } else if (shareResult.status == ShareResultStatus.success) {
        _showSnackBar('分享操作已完成。如果刚才选择了“存储到文件”，请在“文件”App 中查看。');
      } else {
        _showSnackBar('分享面板已关闭；如未保存文件，可再次点击导出。');
      }
    } catch (error) {
      if (mounted) _showSnackBar('Export failed: $error');
    } finally {
      if (mounted) setState(() => _isExporting = false);
    }
  }

  String _confidencePercent(dynamic value) {
    final confidence = value is num ? value : num.tryParse(value?.toString() ?? '');
    if (confidence == null) return '—';
    return '${(confidence * 100).toStringAsFixed(1)}%';
  }

  void _showSnackBar(String message) {
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(content: Text(message)),
    );
  }

  @override
  void dispose() {
    _localService.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final displayedImage = _annotatedImage ?? _imageBytes;
    final canExport = _localService.recordedRunCount > 0 &&
        !_isInferring &&
        !_isExporting &&
        _imageBytes != null;

    return Scaffold(
      appBar: AppBar(
        title: const Text('Single Image Inference'),
        actions: [
          IconButton(
            tooltip: '导出 CSV、JSON 和检测图片',
            onPressed: canExport ? _exportResults : null,
            icon: _isExporting
                ? const SizedBox(
                    width: 20,
                    height: 20,
                    child: CircularProgressIndicator(strokeWidth: 2),
                  )
                : const Icon(Icons.ios_share),
          ),
        ],
      ),
      body: Stack(
        children: [
          Column(
            children: [
              Padding(
                padding: const EdgeInsets.fromLTRB(16, 8, 16, 2),
                child: Row(
                  children: [
                    const Expanded(child: Text('输入图像分辨率（最长边）')),
                    DropdownButton<int>(
                      value: _targetLongEdge,
                      items: const [320, 640, 1280]
                          .map((value) => DropdownMenuItem<int>(
                                value: value,
                                child: Text('$value px'),
                              ))
                          .toList(),
                      onChanged: _isInferring || _isExporting
                          ? null
                          : (value) {
                              if (value != null) {
                                setState(() => _targetLongEdge = value);
                              }
                            },
                    ),
                  ],
                ),
              ),
              Padding(
                padding: const EdgeInsets.fromLTRB(12, 12, 12, 6),
                child: SizedBox(
                  width: double.infinity,
                  child: FilledButton.icon(
                    onPressed: _isModelReady && !_isInferring && !_isExporting
                        ? _pickAndPredict
                        : null,
                    icon: const Icon(Icons.photo_library_outlined),
                    label: const Text('Pick image & run inference'),
                  ),
                ),
              ),
              Padding(
                padding: const EdgeInsets.fromLTRB(12, 6, 12, 12),
                child: SizedBox(
                  width: double.infinity,
                  child: FilledButton.tonalIcon(
                    onPressed: canExport ? _exportResults : null,
                    icon: _isExporting
                        ? const SizedBox(
                            width: 18,
                            height: 18,
                            child: CircularProgressIndicator(strokeWidth: 2),
                          )
                        : const Icon(Icons.file_download_outlined),
                    label: Text(
                      _isExporting
                          ? '正在生成测试数据...'
                          : '导出测试数据（CSV + JSON）',
                    ),
                  ),
                ),
              ),
              if (!_isModelReady)
                const Padding(
                  padding: EdgeInsets.all(8),
                  child: Row(
                    mainAxisAlignment: MainAxisAlignment.center,
                    children: [
                      SizedBox(
                        width: 18,
                        height: 18,
                        child: CircularProgressIndicator(strokeWidth: 2),
                      ),
                      SizedBox(width: 12),
                      Text('Preparing YOLO26 model...'),
                    ],
                  ),
                ),
              if (_isInferring) const LinearProgressIndicator(minHeight: 2),
              if (_lastLatencyMs != null)
                Padding(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 16,
                    vertical: 6,
                  ),
                  child: Row(
                    children: [
                      Expanded(
                        child: Text(
                          'Image: ${_lastImageId ?? '-'}',
                          overflow: TextOverflow.ellipsis,
                        ),
                      ),
                      Text('推理 ${_lastLatencyMs!.toStringAsFixed(1)} ms'),
                    ],
                  ),
                ),
              if (_lastEndToEndMs != null)
                Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 2),
                  child: Text(
                    '预处理 ${(_lastPreprocessingMs ?? 0).toStringAsFixed(1)} ms  |  '
                    '端到端 ${_lastEndToEndMs!.toStringAsFixed(1)} ms  |  '
                    '标注 ${_lastAnnotationMs!.toStringAsFixed(1)} ms  |  '
                    '输入 ${_lastImageWidth}×${_lastImageHeight}',
                    style: Theme.of(context).textTheme.bodySmall,
                  ),
                ),
              if (_lastLatencyMs != null)
                Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 2),
                  child: Text(
                    '当前推理 FPS：${(1000.0 / _lastLatencyMs!).toStringAsFixed(2)}',
                    style: Theme.of(context).textTheme.bodySmall,
                  ),
                ),
              Expanded(
                child: ListView(
                  padding: const EdgeInsets.only(bottom: 48),
                  children: [
                    if (displayedImage != null)
                      Padding(
                        padding: const EdgeInsets.symmetric(horizontal: 12),
                        child: ClipRRect(
                          borderRadius: BorderRadius.circular(12),
                          child: Image.memory(
                            displayedImage,
                            fit: BoxFit.contain,
                          ),
                        ),
                      ),
                    const SizedBox(height: 12),
                    if (_imageBytes != null)
                      Padding(
                        padding: const EdgeInsets.symmetric(horizontal: 16),
                        child: Text(
                          'Detections (${_detections.length})',
                          style: Theme.of(context).textTheme.titleMedium,
                        ),
                      ),
                    for (final detection in _detections)
                      ListTile(
                        dense: true,
                        leading: const Icon(Icons.crop_din),
                        title: Text(
                          (detection['class_name'] ??
                                  detection['className'] ??
                                  detection['label'] ??
                                  detection['name'] ??
                                  detection['class'] ??
                                  'object')
                              .toString(),
                        ),
                        trailing: Text(
                          '${_confidencePercent(detection['confidence'] ?? detection['conf'] ?? detection['score'])}',
                        ),
                      ),
                    if (_detections.isEmpty && displayedImage != null)
                      const Padding(
                        padding: EdgeInsets.all(16),
                        child: Text('No objects detected.'),
                      ),
                    if (_localService.recordedRunCount > 0)
                      Padding(
                        padding: const EdgeInsets.all(16),
                        child: Text(
                          '当前会话已记录 ${_localService.recordedRunCount} 次图片检测，'
                          '成功 ${_localService.successfulRunCount} 次，'
                          '失败 ${_localService.failedRunCount} 次，'
                          '共检测到 ${_localService.totalDetectionCount} 个目标。'
                          '平均推理 FPS：${_localService.averageFps.toStringAsFixed(2)}。'
                          '\n点击“导出测试数据”可通过 iPhone 分享面板保存 CSV、JSON 和标注图片。',
                          style: Theme.of(context).textTheme.bodySmall,
                        ),
                      ),
                  ],
                ),
              ),
            ],
          ),
          if (_versionLabel != null)
            Positioned(
              left: 8,
              bottom: 8,
              child: SafeArea(
                child: Text(
                  _versionLabel!,
                  style: Theme.of(context).textTheme.bodySmall?.copyWith(
                        color: Theme.of(context).colorScheme.onSurfaceVariant,
                      ),
                ),
              ),
            ),
        ],
      ),
    );
  }
}
