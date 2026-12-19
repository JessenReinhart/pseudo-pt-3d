#version 300 es
// Fullscreen triangle generated from gl_VertexID (no VBO required).
// vUv covers [0, 1] over the viewport: (0,0) bottom-left, (1,1) top-right.
precision highp float;

out vec2 vUv;

void main() {
  vec2 pos = vec2(
    (gl_VertexID == 1) ? 3.0 : -1.0,
    (gl_VertexID == 2) ? 3.0 : -1.0
  );
  vUv = pos * 0.5 + 0.5;
  gl_Position = vec4(pos, 0.0, 1.0);
}
