require('dotenv').config();
const express = require('express');
const multer = require('multer');
const tf = require('@tensorflow/tfjs');
const fs = require('fs');
const path = require('path');
const jpeg = require('jpeg-js');
const { PNG } = require('pngjs');

const app = express();
const upload = multer({ storage: multer.memoryStorage() });

let model;
let classNames = [];

// Custom File System IO Handler for TFJS in Node.js
function createFileIOHandler(jsonPath) {
    const dir = path.dirname(jsonPath);
    return {
        load: async () => {
            const modelJson = JSON.parse(fs.readFileSync(jsonPath, 'utf8'));
            const manifest = modelJson.weightsManifest[0];
            const weightSpecs = manifest.weights;
            const weightPaths = manifest.paths;

            const buffers = weightPaths.map(p => fs.readFileSync(path.join(dir, p)));
            const combined = Buffer.concat(buffers);
            const weightData = combined.buffer.slice(
                combined.byteOffset,
                combined.byteOffset + combined.byteLength
            );

            return {
                modelTopology: modelJson.modelTopology,
                format: modelJson.format,
                generatedBy: modelJson.generatedBy,
                convertedBy: modelJson.convertedBy,
                weightSpecs: weightSpecs,
                weightData: weightData
            };
        }
    };
}

// Convert uploaded image buffer into a Tensor [1, 224, 224, 3]
function imageBufferToTensor(buffer, mimeType) {
    if (tf.node && typeof tf.node.decodeImage === 'function') {
        return tf.node.decodeImage(buffer, 3)
            .resizeBilinear([224, 224])
            .expandDims(0)
            .div(255.0);
    }

    let width, height, data;

    if (mimeType === 'image/png' || (buffer[0] === 0x89 && buffer[1] === 0x50)) {
        const png = PNG.sync.read(buffer);
        width = png.width;
        height = png.height;
        data = png.data;
    } else {
        const rawImageData = jpeg.decode(buffer, { useTArray: true });
        width = rawImageData.width;
        height = rawImageData.height;
        data = rawImageData.data;
    }

    const numPixels = width * height;
    const rgbValues = new Float32Array(numPixels * 3);
    for (let i = 0; i < numPixels; i++) {
        rgbValues[i * 3 + 0] = data[i * 4 + 0];
        rgbValues[i * 3 + 1] = data[i * 4 + 1];
        rgbValues[i * 3 + 2] = data[i * 4 + 2];
    }

    return tf.tensor3d(rgbValues, [height, width, 3])
        .resizeBilinear([224, 224])
        .expandDims(0)
        .div(255.0);
}

// Load the CNN model and class names on startup
async function loadModel() {
    try {
        let modelPath = path.resolve('./tfjs_model/model.json');
        if (!fs.existsSync(modelPath) && fs.existsSync(path.resolve('./tfis_model/model.json'))) {
            modelPath = path.resolve('./tfis_model/model.json');
        }

        model = await tf.loadLayersModel(createFileIOHandler(modelPath));
        
        let classesPath = './class_names.txt';
        if (fs.existsSync(classesPath)) {
            const classesText = fs.readFileSync(classesPath, 'utf-8');
            classNames = classesText.split('\n').map(name => name.trim()).filter(Boolean);
        }
        
        if (classNames.length === 0) {
            classNames = ['apple', 'banana', 'bread', 'cheese', 'milk', 'orange', 'tomato'];
        }

        console.log('CNN Model Loaded Successfully! Classes:', classNames);
    } catch (err) {
        console.error('Failed to load CNN model:', err);
    }
}
loadModel();

app.use(express.static('public'));

app.post('/analyze-produce', upload.single('image'), async (req, res) => {
    try {
        if (!req.file) return res.status(400).json({ error: "No image uploaded" });
        if (!model) return res.status(500).json({ error: "Model not loaded yet" });

        const imageTensor = imageBufferToTensor(req.file.buffer, req.file.mimetype);

        // Run prediction
        const prediction = model.predict(imageTensor);
        const scores = await prediction.data();
        
        // Find highest score
        let maxIndex = 0;
        for (let i = 1; i < scores.length; i++) {
            if (scores[i] > scores[maxIndex]) {
                maxIndex = i;
            }
        }
        const detectedFood = classNames[maxIndex] || "Food Item";
        
        // Clean up memory
        imageTensor.dispose();
        prediction.dispose();

        // Send detected food name back to the frontend
        res.json({ 
            status: "success", 
            data: { foodName: detectedFood } 
        });

    } catch (error) {
        console.error("Error analyzing image:", error);
        res.status(500).json({ error: "Failed to analyze image" });
    }
});

app.listen(3000, () => console.log('Server running on http://localhost:3000'));