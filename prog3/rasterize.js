/* combined_webgl_triangles.js
   Single-file implementation for PROG3 triangles assignment (Parts 2-6).
   Requires glMatrix (mat4, mat3, vec3). Include glMatrix before this file.
   Drop into your project and call main() on window load (or use <body onload="main()">).
*/

/* ========== Configuration / Globals ========== */
const INPUT_TRIANGLES_URL = "https://ncsucgclass.github.io/prog3/triangles2.json";
var gl = null;

// WebGL state
var shaderProgram = null;
var vertexBuffer = null;
var normalBuffer = null;
var diffuseBuffer = null;
var vertexTotalCount = 0;

// model sets: each is { start, count, modelMatrix, selected, material }
var models = [];

// Camera initial state (assignment-specified)
var viewEye = vec3.fromValues(0.5, 0.5, -0.5);
var viewCenter = vec3.fromValues(0.5, 0.5, 0.0);
var viewUp = vec3.fromValues(0.0, 1.0, 0.0);

// Attribute / uniform locations
var aPositionLoc, aNormalLoc, aDiffuseLoc;
var uMVPLoc, uModelLoc, uNormalMatrixLoc;
var uLightPosLoc, uEyePosLoc, uAmbientLoc, uDiffuseLoc, uSpecularLoc, uShininessLoc;

// Selection state
var selectedIndex = -1;

var positions = [];
var normals = [];
var diffs = [];


/* ========== Utility: synchronous JSON loader ========== */
function getJSONFile(url, descr) {
    try {
        if ((typeof(url) !== "string") || (typeof(descr) !== "string"))
            throw "getJSONFile: parameter not a string";
        else {
            var httpReq = new XMLHttpRequest();
            httpReq.open("GET", url, false);
            httpReq.send(null);
            var startTime = Date.now();
            while ((httpReq.status !== 200) && (httpReq.readyState !== XMLHttpRequest.DONE)) {
                if ((Date.now() - startTime) > 3000) break;
            }
            if ((httpReq.status !== 200) || (httpReq.readyState !== XMLHttpRequest.DONE))
                throw "Unable to open " + descr + " file!";
            else
                return JSON.parse(httpReq.response);
        }
    } catch (e) {
        console.log(e);
        return String.null;
    }
}

/* ========== Shaders (vertex + fragment) ========== */
const VERTEX_SHADER_SRC = `
attribute vec3 aPosition;
attribute vec3 aNormal;
attribute vec3 aDiffuse;

uniform mat4 uMVP;
uniform mat4 uModel;
uniform mat3 uNormalMatrix;

varying vec3 vNormal;
varying vec3 vPositionWorld;
varying vec3 vDiffuse;

void main(void) {
    gl_Position = uMVP * vec4(aPosition, 1.0);
    vec4 posWorld = uModel * vec4(aPosition, 1.0);
    vPositionWorld = posWorld.xyz;
    vNormal = normalize(uNormalMatrix * aNormal);
    vDiffuse = aDiffuse;
}
`;

const FRAGMENT_SHADER_SRC = `
precision mediump float;

varying vec3 vNormal;
varying vec3 vPositionWorld;
varying vec3 vDiffuse;

uniform vec3 uLightPos;
uniform vec3 uEyePos;
uniform vec3 uAmbientCoeff;
uniform vec3 uDiffuseCoeff;
uniform vec3 uSpecularCoeff;
uniform float uShininess;

void main(void) {
    vec3 N = normalize(vNormal);
    vec3 L = normalize(uLightPos - vPositionWorld);
    vec3 V = normalize(uEyePos - vPositionWorld);
    vec3 H = normalize(L + V);

    vec3 ambient = uAmbientCoeff;
    vec3 diffMat = (length(vDiffuse) > 0.0) ? vDiffuse : uDiffuseCoeff;
    float NdotL = max(dot(N, L), 0.0);
    vec3 diffuse = diffMat * NdotL;
    float NdotH = max(dot(N, H), 0.0);
    vec3 specular = uSpecularCoeff * pow(NdotH, uShininess);

    vec3 color = ambient + diffuse + specular;
    color = clamp(color, 0.0, 1.0);
    gl_FragColor = vec4(color, 1.0);
}
`;

/* ========== Initialize WebGL ========== */
function setupWebGL() {
    var canvas = document.getElementById("myWebGLCanvas");
    if (!canvas) {
        canvas = document.createElement("canvas");
        canvas.id = "myWebGLCanvas";
        canvas.width = 800;
        canvas.height = 600;
        document.body.appendChild(canvas);
    }
    gl = canvas.getContext("webgl");
    if (!gl) throw "unable to create gl context";

    gl.clearColor(0.0, 0.0, 0.0, 1.0);
    gl.clearDepth(1.0);
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
}

/* ========== Shader compilation helper ========== */
function compileAndLinkShaders() {
    var fShader = gl.createShader(gl.FRAGMENT_SHADER);
    gl.shaderSource(fShader, FRAGMENT_SHADER_SRC);
    gl.compileShader(fShader);
    if (!gl.getShaderParameter(fShader, gl.COMPILE_STATUS))
        throw "Fragment shader compile error: " + gl.getShaderInfoLog(fShader);

    var vShader = gl.createShader(gl.VERTEX_SHADER);
    gl.shaderSource(vShader, VERTEX_SHADER_SRC);
    gl.compileShader(vShader);
    if (!gl.getShaderParameter(vShader, gl.COMPILE_STATUS))
        throw "Vertex shader compile error: " + gl.getShaderInfoLog(vShader);

    shaderProgram = gl.createProgram();
    gl.attachShader(shaderProgram, fShader);
    gl.attachShader(shaderProgram, vShader);
    gl.linkProgram(shaderProgram);
    if (!gl.getProgramParameter(shaderProgram, gl.LINK_STATUS))
        throw "Shader program link error: " + gl.getProgramInfoLog(shaderProgram);

    gl.useProgram(shaderProgram);

    aPositionLoc = gl.getAttribLocation(shaderProgram, "aPosition");
    aNormalLoc = gl.getAttribLocation(shaderProgram, "aNormal");
    aDiffuseLoc = gl.getAttribLocation(shaderProgram, "aDiffuse");
    gl.enableVertexAttribArray(aPositionLoc);
    gl.enableVertexAttribArray(aNormalLoc);
    gl.enableVertexAttribArray(aDiffuseLoc);

    uMVPLoc = gl.getUniformLocation(shaderProgram, "uMVP");
    uModelLoc = gl.getUniformLocation(shaderProgram, "uModel");
    uNormalMatrixLoc = gl.getUniformLocation(shaderProgram, "uNormalMatrix");
    uLightPosLoc = gl.getUniformLocation(shaderProgram, "uLightPos");
    uEyePosLoc = gl.getUniformLocation(shaderProgram, "uEyePos");
    uAmbientLoc = gl.getUniformLocation(shaderProgram, "uAmbientCoeff");
    uDiffuseLoc = gl.getUniformLocation(shaderProgram, "uDiffuseCoeff");
    uSpecularLoc = gl.getUniformLocation(shaderProgram, "uSpecularCoeff");
    uShininessLoc = gl.getUniformLocation(shaderProgram, "uShininess");
}

/* ========== Load triangles JSON, build buffers & models[] ========== */
function loadTriangles() {
    var inputTriangles = getJSONFile(INPUT_TRIANGLES_URL, "triangles");
    if (inputTriangles === String.null) return;

    positions = [];
    normals = [];
    diffs = [];
    models = [];

    for (var s = 0; s < inputTriangles.length; s++) {
        var set = inputTriangles[s];
        var verts = set.vertices || [];
        var norms = set.normals || [];
        var tris = set.triangles || [];
        var material = set.material || {};
        var matAmbient = material.ambient || [0.1, 0.1, 0.1];
        var matDiffuse = material.diffuse || [1.0, 1.0, 1.0];
        var matSpecular = material.specular || [1.0, 1.0, 1.0];
        var shininess = (typeof material.n === "number") ? material.n : 32.0;

        var start = positions.length / 3;

        for (var t = 0; t < tris.length; t++) {
            var tri = tris[t];
            for (var j = 0; j < 3; j++) {
                var vi = tri[j];
                var v = verts[vi];
                var n = norms[vi] || [0, 0, 1];
                n = [n[0], n[1], -n[2]]; // Flip Z normal

                positions.push(v[0], v[1], v[2]);
                normals.push(n[0], n[1], n[2]);
                diffs.push(matDiffuse[0], matDiffuse[1], matDiffuse[2]);
            }
        }

        var count = (positions.length / 3) - start;

        models.push({
            start: start,
            count: count,
            modelMatrix: mat4.create(),
            selected: false,
            material: {
                ambient: matAmbient,
                diffuse: matDiffuse,
                specular: matSpecular,
                shininess: shininess
            },
            vertices: verts,
            triangles: tris
        });
    }

    vertexTotalCount = positions.length / 3;

    vertexBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vertexBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(positions), gl.STATIC_DRAW);

    normalBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, normalBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(normals), gl.STATIC_DRAW);

    diffuseBuffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, diffuseBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(diffs), gl.STATIC_DRAW);
}

// ====== Part 7 Custom Scene: Tower on the Mountains ======
function addCustomScene() {
    console.log("Switching to custom scene...");

    // Clear previous scene
    positions = [];
    normals = [];
    diffs = [];
    models = [];
    vertexTotalCount = 0;

    // ===== Mountain base =====
    const mountainVerts = [
        [0.0, 0.0, 0.8], [0.5, 0.6, 0.9], [1.0, 0.0, 0.8],   // center peak
        [0.0, 0.0, 0.8], [0.275, 0.4, 0.8], [0.6, 0.0, 0.8],   // right slope
        [0.4, 0.0, 0.9], [0.7, 0.5, 0.9], [1.0, 0.0, 0.9]    // left ridge
    ];
    const mountainNorms = Array(mountainVerts.length).fill([0, 0, -1]);
    const mountainTris  = [[0,1,2],[3,4,5],[6,7,8]];
    const mountainMat   = {
        ambient:  [0.25, 0.18, 0.12],
        diffuse:  [0.3, 0.7, 0.3],
        specular: [0.3, 0.3, 0.3],
        n: 20
    };

    // ===== Snow caps for all three peaks =====
    const snowCaps = [
        // center
        [[0.45,0.525,0.7],[0.5,0.6,0.7],[0.55,0.525,0.7]],
        // right
        [[0.25,0.35,0.7],[0.3,0.4,0.7],[0.35,0.35,0.7]],
        // left
        [[0.6,0.42,0.6],[0.65,0.5,0.6],[0.7,0.42,0.6]]
    ];
    const snowNorm = [0,0,-1];
    const snowMat = {
        ambient:  [0.9, 0.9, 0.9],
        diffuse:  [1.0, 1.0, 1.0],
        specular: [0.8, 0.8, 0.8],
        n: 50
    };

    // ===== Tower positions =====
    const towerPositions = [
        { x: 0.5, yOff: -0.05 }, // middle
        { x: 0.25, yOff: -0.3 }, // right
        { x: 0.7, yOff: -0.175 }   // left
    ];

    // ===== Materials =====
    const stone = { ambient:[0.2,0.2,0.25], diffuse:[0.8,0.8,0.85], specular:[0.6,0.6,0.6], n:60 };
    const roof  = { ambient:[0.2,0.1,0.1],  diffuse:[0.7,0.2,0.2],   specular:[0.5,0.2,0.2],  n:40 };
    const glow  = { ambient:[0.9,0.7,0.3],  diffuse:[1.0,0.85,0.45], specular:[0.8,0.6,0.3],  n:5 };

    // ===== Push helper =====
    function pushTriangles(verts, norms, tris, mat) {
        const start = vertexTotalCount;
        for (const tri of tris) {
            for (const i of tri) {
                const v = verts[i], n = norms[i];
                positions.push(v[0], v[1], v[2]);
                normals.push(n[0], n[1], n[2]);
                diffs.push(mat.diffuse[0], mat.diffuse[1], mat.diffuse[2]);
                vertexTotalCount++;
            }
        }
        const count = vertexTotalCount - start;
        models.push({
            start, count,
            modelMatrix: mat4.create(),
            selected: false,
            material: {
                ambient: mat.ambient,
                diffuse: mat.diffuse,
                specular: mat.specular,
                shininess: mat.n
            }
        });
    }

    // ===== Tower builder =====
    function buildTower(xCenter, yOffset, colorBase, roofColor, windowColor) {
        const width = 0.1;
        const height = 0.3;
        const depth = 0.05;

        const x1 = xCenter - width/2;
        const x2 = xCenter + width/2;
        const yBottom = 0.55 + yOffset;
        const yTop = yBottom + height;
        const z1 = 0.9;
        const z2 = 0.9 + depth;

        // --- Body ---
        const bodyVerts = [
            [x1,yBottom,z1],[x2,yBottom,z1],[x1,yTop,z1],[x2,yTop,z1],
            [x1,yBottom,z2],[x2,yBottom,z2],[x1,yTop,z2],[x2,yTop,z2]
        ];
        const bodyNorms = [
            [0,0,-1],[0,0,-1],[0,0,-1],[0,0,-1],
            [0,0,1],[0,0,1],[0,0,1],[0,0,1]
        ];
        const bodyTris = [
            [0,1,2],[1,3,2],
            [4,5,6],[5,7,6],
            [0,2,4],[2,6,4],
            [1,3,5],[3,7,5],
            [2,3,6],[3,7,6]
        ];
        pushTriangles(bodyVerts, bodyNorms, bodyTris, colorBase);

        // --- Roof (pyramid wider than tower) ---
        const roofHeight = 0.12;
        const roofWidthFactor = 1.4; // makes base wider
        const rx1 = xCenter - (width * roofWidthFactor)/2;
        const rx2 = xCenter + (width * roofWidthFactor)/2;
        const rz1 = 0.9 - (depth * roofWidthFactor - depth)/2;
        const rz2 = 0.9 + depth * roofWidthFactor - (depth * roofWidthFactor - depth)/2;
        const roofBaseVerts = [
            [rx1, yTop, rz1], [rx2, yTop, rz1], [rx1, yTop, rz2], [rx2, yTop, rz2]
        ];
        const roofApex = [xCenter, yTop + roofHeight, 0.9 + depth/2];
        const roofVerts = [...roofBaseVerts, roofApex];
        const roofTris = [
            [0,1,4],[2,3,4],[0,2,4],[1,3,4]
        ];
        const roofNorms = Array(roofVerts.length).fill([0,0,-1]);
        pushTriangles(roofVerts, roofNorms, roofTris, roofColor);

        // --- Windows (centered, pulled forward) ---
        const w = 0.02, h = 0.04;
        const zFront = z1 - 0.01; // pull OUT slightly in front of tower
        const wx1 = xCenter - w, wx2 = xCenter + w;

        const bodyMid = (yTop + yBottom) / 2;
        const spacing = 0.06;
        const startY = bodyMid - (h + spacing);

        const yLevels = [
            startY,
            startY + (h + spacing),
            startY + 2 * (h + spacing)
        ];

        const windowVerts = [];
        for (const y of yLevels) {
            windowVerts.push(
                [wx1, y, zFront],[wx2, y, zFront],
                [wx1, y + h, zFront],[wx2, y + h, zFront]
            );
        }
        const windowTris = [];
        for (let i = 0; i < windowVerts.length; i += 4) {
            windowTris.push([i,i+1,i+2],[i+1,i+3,i+2]);
        }
        const windowNorms = Array(windowVerts.length).fill([0,0,-1]);
        pushTriangles(windowVerts, windowNorms, windowTris, windowColor);
    }

    // ===== Build scene =====
    pushTriangles(mountainVerts, mountainNorms, mountainTris, mountainMat);
    for (const snow of snowCaps)
        pushTriangles(snow, [snowNorm,snowNorm,snowNorm], [[0,1,2]], snowMat);
    for (const t of towerPositions)
        buildTower(t.x, t.yOff, stone, roof, glow);

    // ===== Upload buffers =====
    gl.bindBuffer(gl.ARRAY_BUFFER, vertexBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(positions), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, normalBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(normals), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, diffuseBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(diffs), gl.STATIC_DRAW);

    console.log("Custom scene loaded:", models.length, "models,", vertexTotalCount, "vertices");
}




// Press "!" to toggle your custom scene
window.addEventListener("keydown", (ev)=>{
    if (ev.key === "!") addCustomScene();
});


/* ========== Render loop ========== */
function renderTriangles() {
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    var proj = mat4.create();
    var fovy = Math.PI / 2.0; // 90 degrees
    var aspect = gl.canvas.clientWidth / gl.canvas.clientHeight;
    mat4.perspective(proj, fovy, aspect, 0.1, 100.0);

    var view = mat4.create();
    mat4.lookAt(view, viewEye, viewCenter, viewUp);

    gl.useProgram(shaderProgram);
    gl.uniform3fv(uLightPosLoc, [-0.5, 1.5, -0.5]);
    gl.uniform3fv(uEyePosLoc, viewEye);

    gl.bindBuffer(gl.ARRAY_BUFFER, vertexBuffer);
    gl.vertexAttribPointer(aPositionLoc, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, normalBuffer);
    gl.vertexAttribPointer(aNormalLoc, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, diffuseBuffer);
    gl.vertexAttribPointer(aDiffuseLoc, 3, gl.FLOAT, false, 0, 0);

    for (var i = 0; i < models.length; i++) {
        var m = models[i];
        var modelToUse = mat4.clone(m.modelMatrix);
        if (m.selected) mat4.scale(modelToUse, modelToUse, [1.2, 1.2, 1.2]);

        var mv = mat4.create();
        mat4.multiply(mv, view, modelToUse);
        var mvp = mat4.create();
        mat4.multiply(mvp, proj, mv);

        var normalMat3 = mat3.create();
        mat3.normalFromMat4(normalMat3, mv);

        gl.uniformMatrix4fv(uMVPLoc, false, mvp);
        gl.uniformMatrix4fv(uModelLoc, false, modelToUse);
        gl.uniformMatrix3fv(uNormalMatrixLoc, false, normalMat3);

        var mat = m.material;
        gl.uniform3fv(uAmbientLoc, mat.ambient);
        gl.uniform3fv(uDiffuseLoc, mat.diffuse);
        gl.uniform3fv(uSpecularLoc, mat.specular);
        gl.uniform1f(uShininessLoc, mat.shininess);

        gl.drawArrays(gl.TRIANGLES, m.start, m.count);
    }

    requestAnimationFrame(renderTriangles);
}

/* ========== Input handling: camera and model transforms ========== */

function rotateViewAroundEyeY(angle) {
    var dir = vec3.create();
    vec3.subtract(dir, viewCenter, viewEye);
    var rot = mat4.create();
    mat4.rotateY(rot, rot, angle);
    var nd = vec3.create();
    vec3.transformMat4(nd, dir, rot);
    vec3.add(viewCenter, viewEye, nd);
}

function rotateViewPitch(angle) {
    var dir = vec3.create();
    vec3.subtract(dir, viewCenter, viewEye);
    var right = vec3.create();
    vec3.cross(right, dir, viewUp);
    vec3.normalize(right, right);
    var rot = mat4.create();
    mat4.rotate(rot, rot, angle, right);
    var nd = vec3.create();
    vec3.transformMat4(nd, dir, rot);
    vec3.add(viewCenter, viewEye, nd);
}

function translateSelectedModelBy(vec, distance) {
    if (selectedIndex < 0 || selectedIndex >= models.length) return;
    var m = models[selectedIndex];
    // We want to translate after rotation, so post-multiply translation: model = model * T
    // To apply translation after existing transforms we multiply on the right:
    var T = mat4.create();
    mat4.translate(T, T, [vec[0] * distance, vec[1] * distance, vec[2] * distance]);
    mat4.multiply(m.modelMatrix, m.modelMatrix, T); // model = model * T
}

function rotateSelectedModel(axis, angle) {
    if (selectedIndex < 0 || selectedIndex >= models.length) return;
    var m = models[selectedIndex];

    // Compute model center at rotation time (average of unique vertices)
    var verts = m.vertices;
    var tris = m.triangles;
    var cx = 0, cy = 0, cz = 0;
    var seen = {}, numUnique = 0;

    for (var t = 0; t < tris.length; t++) {
        var tri = tris[t];
        for (var j = 0; j < 3; j++) {
            var vi = tri[j];
            if (!seen.hasOwnProperty(vi)) {
                seen[vi] = true;
                var v = verts[vi];
                cx += v[0]; cy += v[1]; cz += v[2];
                numUnique++;
            }
        }
    }
    if (numUnique > 0) { cx/=numUnique; cy/=numUnique; cz/=numUnique; }

    // Apply selection scale if needed
    var effectiveModel = mat4.clone(m.modelMatrix);
    if (m.selected) mat4.scale(effectiveModel, effectiveModel, [1.2,1.2,1.2]);

    var center4 = vec4.fromValues(cx, cy, cz, 1.0);
    var worldCenter4 = vec4.create();
    vec4.transformMat4(worldCenter4, center4, effectiveModel);
    var worldCenter = vec3.fromValues(worldCenter4[0], worldCenter4[1], worldCenter4[2]);

    var T1 = mat4.create();
    mat4.translate(T1, T1, [-worldCenter[0], -worldCenter[1], -worldCenter[2]]);
    var T2 = mat4.create();
    mat4.translate(T2, T2, worldCenter);

    var R = mat4.create();
    if (axis==="X") mat4.rotateX(R,R,angle);
    else if (axis==="Y") mat4.rotateY(R,R,angle);
    else if (axis==="Z") mat4.rotateZ(R,R,angle);

    var temp = mat4.create();
    mat4.multiply(temp,R,T1);
    mat4.multiply(temp,T2,temp);
    var newModel = mat4.create();
    mat4.multiply(newModel,temp,m.modelMatrix);
    m.modelMatrix = newModel;
}

function selectNextModel() {
    if (models.length === 0) return;
    if (selectedIndex >= 0) models[selectedIndex].selected = false;
    selectedIndex = (selectedIndex + 1) % models.length;
    models[selectedIndex].selected = true;
}

function selectPrevModel() {
    if (models.length === 0) return;
    if (selectedIndex >= 0) models[selectedIndex].selected = false;
    selectedIndex = (selectedIndex - 1 + models.length) % models.length;
    if (selectedIndex >= 0) models[selectedIndex].selected = true;
}

function deselectAll() {
    for (var i = 0; i < models.length; i++) models[i].selected = false;
    selectedIndex = -1;
}

/* ========== Keyboard handlers ========== */
function setupKeyboardHandlers() {
    window.addEventListener("keydown", function(ev){
        var speed = 0.025, rotAngle = Math.PI/180.0;
        var forward = vec3.create(); vec3.subtract(forward,viewCenter,viewEye); vec3.normalize(forward,forward);
        var right = vec3.create(); vec3.cross(right,forward,viewUp); vec3.normalize(right,right);
        var up = vec3.create(); vec3.cross(up,right,forward); vec3.normalize(up,up);

        switch(ev.key){
            case 'a': vec3.scaleAndAdd(viewEye,viewEye,right,-speed); vec3.scaleAndAdd(viewCenter,viewCenter,right,-speed); break;
            case 'd': vec3.scaleAndAdd(viewEye,viewEye,right,speed); vec3.scaleAndAdd(viewCenter,viewCenter,right,speed); break;
            case 'w': vec3.scaleAndAdd(viewEye,viewEye,forward,speed); vec3.scaleAndAdd(viewCenter,viewCenter,forward,speed); break;
            case 's': vec3.scaleAndAdd(viewEye,viewEye,forward,-speed); vec3.scaleAndAdd(viewCenter,viewCenter,forward,-speed); break;
            case 'q': vec3.scaleAndAdd(viewEye,viewEye,up,speed); vec3.scaleAndAdd(viewCenter,viewCenter,up,speed); break;
            case 'e': vec3.scaleAndAdd(viewEye,viewEye,up,-speed); vec3.scaleAndAdd(viewCenter,viewCenter,up,-speed); break;

            case 'A': rotateViewAroundEyeY(rotAngle); break;
            case 'D': rotateViewAroundEyeY(-rotAngle); break;
            case 'W': rotateViewPitch(rotAngle); break;
            case 'S': rotateViewPitch(-rotAngle); break;

            case 'ArrowRight': selectNextModel(); break;
            case 'ArrowLeft': selectPrevModel(); break;
            case ' ': deselectAll(); break;

            case 'k': translateSelectedModelBy(right,-speed); break;
            case ';': translateSelectedModelBy(right,speed); break;
            case 'o': translateSelectedModelBy(forward,speed); break;
            case 'l': translateSelectedModelBy(forward,-speed); break;
            case 'i': translateSelectedModelBy(up,speed); break;
            case 'p': translateSelectedModelBy(up,-speed); break;

            case 'K': rotateSelectedModel("Y",rotAngle); break;
            case ':': rotateSelectedModel("Y",-rotAngle); break;
            case 'O': rotateSelectedModel("X",rotAngle); break;
            case 'L': rotateSelectedModel("X",-rotAngle); break;
            case 'I': rotateSelectedModel("Z",rotAngle); break;
            case 'P': rotateSelectedModel("Z",-rotAngle); break;

            default: return;
        }
    }, false);
}

/* ========== Entry point ========== */
function main(){
    try{
        setupWebGL();
        compileAndLinkShaders();
        loadTriangles();
        setupKeyboardHandlers();
        gl.clearColor(0.05,0.05,0.05,1.0);
        requestAnimationFrame(renderTriangles);
    } catch(e){ console.log(e); }
}

window.onload = main;
