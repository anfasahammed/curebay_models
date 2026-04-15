# CureBay Flutter Integration — Hindi Voice (Vosk) + Image (TFLite)

This document gives you the exact code to wire both ML models into your Android APK.

## 1. Add dependencies to `pubspec.yaml`

```yaml
dependencies:
  flutter:
    sdk: flutter

  # Voice recording + Vosk ASR (Hindi)
  vosk_flutter: ^0.3.46         # offline Hindi speech recognition
  permission_handler: ^11.3.1   # mic permission

  # Image classification
  tflite_flutter: ^0.10.4       # offline TFLite inference
  camera: ^0.10.6               # camera capture
  image: ^4.3.0                 # image preprocessing

  # XGBoost models (ONNX)
  onnxruntime: ^1.4.1

  # General
  yaml: ^3.1.2
  path_provider: ^2.1.4
```

Run `flutter pub get`.

## 2. Bundle the model files

Create `android/app/src/main/assets/` and drop:

```
assets/
├── models/
│   ├── skin_classifier.tflite           ← from Colab notebook
│   ├── skin_classifier_labels.json
│   ├── disease_model.onnx               ← from train_models.py
│   ├── triage_model.onnx
│   ├── label_encoders.json
│   └── feature_schema.json
├── vosk/
│   └── vosk-model-small-hi-0.22/        ← unzipped Hindi Vosk model (~50 MB)
├── chief_complaints.yaml
├── treatment_guidance.yaml
└── symptom_dictionary.yaml
```

In `pubspec.yaml`:
```yaml
flutter:
  assets:
    - assets/models/
    - assets/vosk/
    - assets/chief_complaints.yaml
    - assets/treatment_guidance.yaml
    - assets/symptom_dictionary.yaml
```

## 3. Voice input — Hindi ASR (Vosk)

### `lib/services/voice_service.dart`

```dart
import 'dart:async';
import 'package:vosk_flutter/vosk_flutter.dart';
import 'package:permission_handler/permission_handler.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:path_provider/path_provider.dart';
import 'dart:io';

class VoiceService {
  late final VoskFlutterPlugin _vosk;
  Model? _model;
  Recognizer? _recognizer;
  SpeechService? _speechService;

  /// Initialize once at app startup.
  Future<void> init() async {
    final status = await Permission.microphone.request();
    if (!status.isGranted) {
      throw Exception('Microphone permission denied');
    }

    _vosk = VoskFlutterPlugin.instance();

    // Copy bundled Vosk Hindi model from assets to app storage (one-time)
    final modelPath = await _copyModelFromAssets(
      'assets/vosk/vosk-model-small-hi-0.22',
    );

    _model = await _vosk.createModel(modelPath);
    _recognizer = await _vosk.createRecognizer(
      model: _model!,
      sampleRate: 16000,
    );
    _speechService = await _vosk.initSpeechService(_recognizer!);
  }

  Future<String> _copyModelFromAssets(String assetPath) async {
    final docDir = await getApplicationDocumentsDirectory();
    final destDir = Directory('${docDir.path}/$assetPath');
    if (await destDir.exists()) return destDir.path;
    await destDir.create(recursive: true);

    // Files in vosk-model-small-hi-0.22
    final files = [
      'am/final.mdl',
      'conf/mfcc.conf', 'conf/model.conf',
      'graph/HCLG.fst', 'graph/words.txt',
      'graph/phones/word_boundary.int',
      'ivector/final.dubm', 'ivector/final.ie', 'ivector/final.mat',
      'ivector/global_cmvn.stats', 'ivector/online_cmvn.conf',
      'ivector/splice.conf',
    ];
    for (final f in files) {
      final data = await rootBundle.load('$assetPath/$f');
      final outFile = File('${destDir.path}/$f');
      await outFile.create(recursive: true);
      await outFile.writeAsBytes(data.buffer.asUint8List());
    }
    return destDir.path;
  }

  Stream<String> startListening() {
    _speechService!.start();
    return _speechService!.onPartial();
  }

  Future<String> stopListening() async {
    await _speechService!.stop();
    final result = await _speechService!.onResult().first;
    return result;
  }

  Future<void> dispose() async {
    await _speechService?.dispose();
    _recognizer?.dispose();
    _model?.dispose();
  }
}
```

### `lib/screens/voice_input_screen.dart`

```dart
class VoiceInputScreen extends StatefulWidget {
  @override _State createState() => _State();
}

class _State extends State<VoiceInputScreen> {
  final voice = VoiceService();
  String transcript = '';
  bool listening = false;

  @override
  void initState() { super.initState(); voice.init(); }

  @override
  Widget build(BuildContext c) {
    return Scaffold(
      appBar: AppBar(title: Text('बोलकर बताएं  (Tap & speak in Hindi)')),
      body: Center(child: Column(mainAxisAlignment: MainAxisAlignment.center, children: [
        Padding(padding: EdgeInsets.all(24),
          child: Text(transcript.isEmpty ? '...' : transcript,
                      style: TextStyle(fontSize: 22), textAlign: TextAlign.center)),
        SizedBox(height: 32),
        GestureDetector(
          onTapDown: (_) {
            setState(() => listening = true);
            voice.startListening().listen((partial) {
              setState(() => transcript = partial);
            });
          },
          onTapUp: (_) async {
            final finalText = await voice.stopListening();
            setState(() {
              listening = false;
              transcript = finalText;
            });
            // Pass transcript to symptom extractor → chip auto-tick
            Navigator.pushNamed(c, '/chips', arguments: finalText);
          },
          child: CircleAvatar(
            radius: 64,
            backgroundColor: listening ? Colors.red : Colors.blue,
            child: Icon(Icons.mic, size: 64, color: Colors.white),
          ),
        ),
        SizedBox(height: 16),
        Text(listening ? 'सुन रहा हूँ ... (Listening)' : 'दबाकर बोलें (Hold to speak)',
             style: TextStyle(fontSize: 16)),
      ])),
    );
  }
}
```

## 4. Image input — Skin/wound classification (TFLite)

### `lib/services/image_classifier.dart`

```dart
import 'dart:io';
import 'dart:typed_data';
import 'dart:convert';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:image/image.dart' as img;
import 'package:flutter/services.dart' show rootBundle;

class ImageClassifier {
  late Interpreter _interpreter;
  late List<String> _classes;
  late Map<String, String> _symptomMapping;
  static const int IMG_SIZE = 224;

  Future<void> init() async {
    _interpreter = await Interpreter.fromAsset(
      'assets/models/skin_classifier.tflite',
      options: InterpreterOptions()..threads = 2,
    );

    final labelsJson = await rootBundle.loadString(
      'assets/models/skin_classifier_labels.json'
    );
    final labels = jsonDecode(labelsJson);
    _classes = List<String>.from(labels['classes']);
    _symptomMapping = Map<String, String>.from(labels['symptom_mapping']);
  }

  /// Returns: { 'class': 'skin_lesion_serious',
  ///            'symptom_id': 'sym_skin_ulcer',
  ///            'confidence': 0.87 }
  Map<String, dynamic> classify(File imageFile) {
    final bytes = imageFile.readAsBytesSync();
    var image = img.decodeImage(bytes)!;
    image = img.copyResize(image, width: IMG_SIZE, height: IMG_SIZE);

    // Build [1, 224, 224, 3] float32 input
    final input = List.generate(1, (_) => List.generate(IMG_SIZE, (y) {
      return List.generate(IMG_SIZE, (x) {
        final pixel = image.getPixel(x, y);
        return [pixel.r / 255.0, pixel.g / 255.0, pixel.b / 255.0];
      });
    }));

    final output = List.filled(1 * _classes.length, 0.0)
                       .reshape([1, _classes.length]);
    _interpreter.run(input, output);

    final probs = (output[0] as List).cast<double>();
    int bestIdx = 0;
    for (int i = 1; i < probs.length; i++) {
      if (probs[i] > probs[bestIdx]) bestIdx = i;
    }
    final cls = _classes[bestIdx];
    return {
      'class':       cls,
      'symptom_id':  _symptomMapping[cls] ?? 'sym_skin_rash',
      'confidence':  probs[bestIdx],
      'all_probs':   Map.fromIterables(_classes, probs),
    };
  }

  void dispose() => _interpreter.close();
}
```

### `lib/screens/camera_screen.dart`

```dart
class CameraScreen extends StatefulWidget {
  @override _State createState() => _State();
}

class _State extends State<CameraScreen> {
  final classifier = ImageClassifier();
  CameraController? cam;

  @override
  void initState() {
    super.initState();
    classifier.init();
    _initCamera();
  }

  Future<void> _initCamera() async {
    final cameras = await availableCameras();
    cam = CameraController(cameras.first, ResolutionPreset.medium);
    await cam!.initialize();
    setState(() {});
  }

  Future<void> _capture() async {
    final image = await cam!.takePicture();
    final result = classifier.classify(File(image.path));
    showDialog(context: context, builder: (_) => AlertDialog(
      title: Text('पता चला: ${result['class']}'),
      content: Text('Confidence: ${(result['confidence']*100).toStringAsFixed(1)}%\n'
                    'Symptom: ${result['symptom_id']}'),
      actions: [TextButton(
        onPressed: () {
          Navigator.pop(context);
          Navigator.pushReplacementNamed(context, '/chips',
            arguments: {'auto_tick': [result['symptom_id']]});
        },
        child: Text('आगे बढ़ें (Continue)'),
      )],
    ));
  }

  @override
  Widget build(BuildContext c) {
    if (cam == null || !cam!.value.isInitialized) {
      return Center(child: CircularProgressIndicator());
    }
    return Scaffold(
      body: Stack(children: [
        CameraPreview(cam!),
        Positioned(bottom: 32, left: 0, right: 0, child: Center(
          child: FloatingActionButton(
            onPressed: _capture,
            child: Icon(Icons.camera_alt, size: 32),
          ),
        )),
      ]),
    );
  }
}
```

## 5. ONNX (XGBoost models)

```dart
import 'package:onnxruntime/onnxruntime.dart';
import 'dart:typed_data';

class TriageModel {
  late OrtSession _diseaseSession;
  late OrtSession _triageSession;
  late List<String> _featureOrder;
  late List<String> _diseaseClasses;
  late List<String> _triageClasses;

  Future<void> init() async {
    OrtEnv.instance.init();

    final dBytes = await rootBundle.load('assets/models/disease_model.onnx');
    _diseaseSession = OrtSession.fromBuffer(
      dBytes.buffer.asUint8List(), OrtSessionOptions());

    final tBytes = await rootBundle.load('assets/models/triage_model.onnx');
    _triageSession = OrtSession.fromBuffer(
      tBytes.buffer.asUint8List(), OrtSessionOptions());

    final encJson = jsonDecode(await rootBundle.loadString(
      'assets/models/label_encoders.json'));
    _diseaseClasses = List<String>.from(encJson['disease_classes']);
    _triageClasses  = List<String>.from(encJson['triage_classes']);
    _featureOrder   = List<String>.from(encJson['feature_order']);
  }

  Map<String, dynamic> predict(List<double> featureVector) {
    final input = OrtValueTensor.createTensorWithDataList(
      Float32List.fromList(featureVector), [1, featureVector.length]);

    final dOut = _diseaseSession.run(OrtRunOptions(), {'input': input});
    final tOut = _triageSession.run(OrtRunOptions(), {'input': input});

    final tLabel = tOut[0]!.value as List;
    final triage = _triageClasses[tLabel[0] as int];

    input.release();
    return {
      'top_diseases': _topK(dOut[1]!.value, 3),
      'triage':       triage,
    };
  }

  List<Map<String, dynamic>> _topK(dynamic probs, int k) {
    final p = (probs as List)[0] as List;
    final indexed = List.generate(p.length,
      (i) => MapEntry(i, (p[i] as num).toDouble()));
    indexed.sort((a, b) => b.value.compareTo(a.value));
    return indexed.take(k).map((e) => {
      'disease': _diseaseClasses[e.key],
      'probability': e.value,
    }).toList();
  }
}
```

## 6. Full app flow

```
┌────────────────────────────────────────────────────────────┐
│  HOME SCREEN                                                │
│  Worker taps 🎤 OR taps a chief-complaint icon              │
└──────────────────┬─────────────────────────┬────────────────┘
                   │                         │
                   ▼                         ▼
        ┌──────────────────┐      ┌──────────────────────┐
        │ VOICE SCREEN     │      │ COMPLAINT GRID       │
        │ vosk_flutter     │      │ (8 icons in Hindi)   │
        │ → Hindi text     │      └──────┬───────────────┘
        └──────┬───────────┘             │
               │                          │
               ▼                          ▼
   symptom_extractor (Dart port)    chief complaint chosen
   matches Hindi colloquials              │
               │                          │
               └─────────────┬────────────┘
                             ▼
                ┌──────────────────────────┐
                │ CHIP SCREEN              │
                │ chips pre-ticked from    │
                │ voice/image inputs       │
                └────────┬─────────────────┘
                         ▼
                ┌──────────────────────────┐
                │ CAMERA (if 'skin' chosen)│
                │ → image_classifier.dart  │
                └────────┬─────────────────┘
                         ▼
                ┌──────────────────────────┐
                │ RED-FLAG Y/N SCREEN      │
                └────────┬─────────────────┘
                         ▼
                ┌──────────────────────────┐
                │ DEMOGRAPHICS + VITALS    │
                └────────┬─────────────────┘
                         ▼
                Build 85-feature vector
                         ▼
                ┌──────────────────────────┐
                │ TriageModel.predict()    │
                │ (ONNX: disease + triage) │
                └────────┬─────────────────┘
                         ▼
                Apply red-flag override
                         ▼
                ┌──────────────────────────┐
                │ RESULT SCREEN            │
                │ Color-coded triage card  │
                │ + DO/DON'T from          │
                │   treatment_guidance.yaml│
                └──────────────────────────┘
```

## 7. Build the APK

```bash
flutter build apk --release
```

Estimated APK size: **~80-90 MB**
- App code: ~15 MB
- TFLite skin model: ~3 MB
- ONNX models: ~2 MB
- Vosk Hindi model: ~50 MB
- YAML configs: <100 KB

Runs offline on any Android 6+ phone with 2 GB RAM.

## 8. Test scenarios

1. Tap mic → say "rogi ko bukhar aur ulti ho rahi hai" (Hindi: patient has fever and vomiting) → verify chips auto-tick
2. Tap "Skin/wound" → camera opens → take photo → verify classification
3. Complete full flow → see triage card with DO/DO NOT instructions

## Note on language coverage

This v1 ships **Hindi only**. Hindi is widely understood across northern India including Bihar, UP, MP, Jharkhand, and large parts of Chhattisgarh — covering CureBay's expansion target states. For Odisha specifically, many ASHA workers also use Hindi for patient interaction; v2 can add Odia via AI4Bharat IndicConformer when CureBay rolls out the app at scale.
