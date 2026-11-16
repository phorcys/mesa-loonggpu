#version 450
/* Vertex stage for gs_layer.geom: it only has to produce gl_Position and one
 * varying, so the geometry shader below is the shape under test. */
layout(location = 0) in vec4 position;
void main() {
   gl_Position = position;
}
