// WebGL 2 6-Pass Depth Peeling 3D 数学渲染器（零拷贝 GPU Surface 直显）

let math3dWebGL2 = undefined;
const math3dCache = new Map();

function compileGLSL(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    console.warn("math3d shader error:", gl.getShaderInfoLog(sh));
    return null;
  }
  return sh;
}

function linkProgram(gl, vsSrc, fsSrc) {
  const vs = compileGLSL(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileGLSL(gl, gl.FRAGMENT_SHADER, fsSrc);
  if (!vs || !fs) return null;
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    console.warn("math3d link error:", gl.getProgramInfoLog(prog));
    return null;
  }
  // 自动把所有 uniform block 绑定到 0、所有 sampler2D 绑定到纹理单元 0（兼容 naga 生成名）
  const blocks = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORM_BLOCKS);
  for (let i = 0; i < blocks; i++) {
    gl.uniformBlockBinding(prog, i, 0);
  }
  gl.useProgram(prog);
  const uniforms = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < uniforms; i++) {
    const info = gl.getActiveUniform(prog, i);
    if (info && (info.type === gl.SAMPLER_2D || info.type === gl.SAMPLER_2D_SHADOW)) {
      const loc = gl.getUniformLocation(prog, info.name);
      if (loc) gl.uniform1i(loc, 0);
    }
  }
  return prog;
}

function initMath3DWebGL2(vsSrc, fsPeelSrc, vsFullSrc, fsUnderSrc) {
  const canvas = document.createElement("canvas");
  const gl = canvas.getContext("webgl2", {
    antialias: false,
    alpha: true,
    depth: true,
    premultipliedAlpha: true,
    preserveDrawingBuffer: true,
  });
  if (!gl) return null;
  const peelProg = linkProgram(gl, vsSrc, fsPeelSrc);
  const underProg = linkProgram(gl, vsFullSrc, fsUnderSrc);
  if (!peelProg || !underProg) return null;

  const vao = gl.createVertexArray();
  const emptyVao = gl.createVertexArray();
  const vbo = gl.createBuffer();
  const ibo = gl.createBuffer();
  const ubo = gl.createBuffer();
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 40, 0);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 40, 12);
  gl.enableVertexAttribArray(2);
  gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 40, 24);
  gl.bindVertexArray(null);

  const surfaces = globalThis.__nshGpuSurfaces ?? (globalThis.__nshGpuSurfaces = new Map());
  const surfaceId = 1;
  surfaces.set(surfaceId, canvas);

  return {
    surfaceId,
    canvas, gl, peelProg, underProg, vao, emptyVao, vbo, ibo, ubo,
    targets: null,
    uploadedMeshHash: NaN,
    uploadedIndexCount: 0,
    lastFrameKey: "",
  };
}

function ensurePeelTargets(state, width, height) {
  const { gl } = state;
  if (state.targets && state.targets.width === width && state.targets.height === height) {
    return state.targets;
  }
  const makeColorTex = () => {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    return tex;
  };
  const makeDepthTex = () => {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.NONE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.DEPTH_COMPONENT32F, width, height, 0, gl.DEPTH_COMPONENT, gl.FLOAT, null);
    return tex;
  };

  const peelColorTex = makeColorTex();
  const accumTex = makeColorTex();
  const depthTex = [makeDepthTex(), makeDepthTex()];
  const peelFbo = [gl.createFramebuffer(), gl.createFramebuffer()];
  for (let i = 0; i < 2; i++) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, peelFbo[i]);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, peelColorTex, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, depthTex[i], 0);
  }
  const accumFbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, accumFbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, accumTex, 0);
  const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.bindTexture(gl.TEXTURE_2D, null);
  state.targets = ok ? { width, height, peelColorTex, accumTex, depthTex, peelFbo, accumFbo } : null;
  return state.targets;
}

export function rasterize_math3d_webgl2(
  vsSrc, fsPeelSrc, vsFullSrc, fsUnderSrc,
  vertices, indices, viewProj, boxMin, boxMax, camDir, width, height, meshHash
) {
  if (!globalThis.document?.body || !(width > 0 && height > 0) || indices.length === 0) return 0;

  if (math3dWebGL2 === undefined) math3dWebGL2 = initMath3DWebGL2(vsSrc, fsPeelSrc, vsFullSrc, fsUnderSrc);
  if (!math3dWebGL2) return 0;
  const state = math3dWebGL2;
  const { surfaceId, canvas, gl, peelProg, underProg, vao, emptyVao, vbo, ibo, ubo } = state;
  if (gl.isContextLost()) return 0;

  const frameKey = `${meshHash}|${width}|${height}|${viewProj[0].toFixed(4)}|${viewProj[5].toFixed(4)}|${camDir[0].toFixed(3)},${camDir[1].toFixed(3)},${camDir[2].toFixed(3)}`;
  if (state.lastFrameKey === frameKey && canvas.width === width && canvas.height === height) {
    return surfaceId;
  }

  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;

  const targets = ensurePeelTargets(state, width, height);
  if (!targets) return 0;

  gl.viewport(0, 0, width, height);
  // 网格内容未变化时跳过 VBO/IBO 上传，旋转相机 0 顶点上传开销
  if (state.uploadedMeshHash !== meshHash || state.uploadedIndexCount !== indices.length) {
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    state.uploadedMeshHash = meshHash;
    state.uploadedIndexCount = indices.length;
  }

  // 清空累积层与备用深度缓冲
  gl.bindFramebuffer(gl.FRAMEBUFFER, targets.accumFbo);
  gl.clearColor(0, 0, 0, 0);
  gl.clear(gl.COLOR_BUFFER_BIT);
  gl.bindFramebuffer(gl.FRAMEBUFFER, targets.peelFbo[1]);
  gl.clearDepth(1.0);
  gl.clear(gl.DEPTH_BUFFER_BIT);

  const uniformData = new Float32Array(28);
  uniformData.set(viewProj, 0);
  uniformData.set(boxMin, 16);
  uniformData.set(boxMax, 20);
  gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, ubo);

  // 4-Pass Depth Peeling：逐层从前向后剥离 + Under 合成
  for (let pass = 0; pass < 6; pass++) {
    const writeIdx = pass % 2;
    const readIdx = (pass + 1) % 2;

    gl.bindFramebuffer(gl.FRAMEBUFFER, targets.peelFbo[writeIdx]);
    gl.disable(gl.BLEND);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS);
    gl.depthMask(true);
    gl.clearColor(0, 0, 0, 0);
    gl.clearDepth(1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    gl.useProgram(peelProg);
    uniformData.set([camDir[0], camDir[1], camDir[2], pass], 24);
    gl.bindBuffer(gl.UNIFORM_BUFFER, ubo);
    gl.bufferData(gl.UNIFORM_BUFFER, uniformData, gl.DYNAMIC_DRAW);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, targets.depthTex[readIdx]);
    gl.bindVertexArray(vao);
    gl.drawElements(gl.TRIANGLES, indices.length, gl.UNSIGNED_INT, 0);
    gl.bindVertexArray(null);
    gl.bindTexture(gl.TEXTURE_2D, null);

    // 前到后 Under 混合到累积缓冲
    gl.bindFramebuffer(gl.FRAMEBUFFER, targets.accumFbo);
    gl.disable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE_MINUS_DST_ALPHA, gl.ONE);
    gl.useProgram(underProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, targets.peelColorTex);
    gl.bindVertexArray(emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  // WebGL 帧缓冲原点在左下角，Blit 到默认 canvas 时翻转 Y 轴使其与 2D Canvas 顶左原点像素级对齐
  gl.bindFramebuffer(gl.READ_FRAMEBUFFER, targets.accumFbo);
  gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
  gl.blitFramebuffer(0, 0, width, height, 0, height, width, 0, gl.COLOR_BUFFER_BIT, gl.NEAREST);
  gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);

  state.lastFrameKey = frameKey;
  // 零拷贝返回 WebGL2 canvas 句柄，由 nsh.js 直接 cx.drawImage(surface, ...) GPU-to-GPU 合成
  return surfaceId;
}
