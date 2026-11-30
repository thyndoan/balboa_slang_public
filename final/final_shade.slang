// Draw a mesh with vertex colors and Blinn-Phong lighting.
// Based on our hw2/hw2_7.slang. Changes from HW2.7:
//   - the color comes from vertex colors, not a texture
//   - Blinn-Phong (half vector) instead of Phong (reflect vector)
//   - flip the normal when we see the back side
//   - night lighting: sky ambient + rim light, and glowing (emissive) objects

StructuredBuffer<float3> vertices;
StructuredBuffer<float3> vertex_normals;
StructuredBuffer<float3> vertex_colors;
uniform float4x4 MVP;
uniform float4x4 model_matrix;
uniform float3x3 normal_matrix; // inverse transpose of the top-left 3x3 of model_matrix
uniform float3 light_dir;
uniform float3 light_color;
uniform float3 camera_position;
uniform float3 Ks;
uniform float exponent;
uniform float3 ambient;   // sky light from all directions (night blue)
uniform float3 rim;       // light around the edges (outline from the moon)
uniform float emissive;   // > 0: the object glows (moon, stars, fireflies)

struct VertexOutput {
    float4 position : SV_Position;
    float3 world_position : TEXCOORD0;
    float3 world_normal : TEXCOORD1;
    float3 color : COLOR0;
};

// Vertex shader: same as HW2.7, plus the vertex color.
[shader("vertex")]
VertexOutput vertex_main(uint vid : SV_VertexID) {
    VertexOutput output;
    float4 p = float4(vertices[vid], 1.0);
    output.position = mul(MVP, p);
    output.world_position = mul(model_matrix, p).xyz;
    output.world_normal = mul(normal_matrix, vertex_normals[vid]);
    output.color = vertex_colors[vid];
    return output;
}

[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_Target {
    // Glowing objects ignore the lights.
    if (emissive > 0.0) {
        return float4(input.color * emissive, 1.0);
    }

    float3 n = normalize(input.world_normal);
    float3 l = normalize(light_dir);
    float3 v = normalize(camera_position - input.world_position);

    // Show both sides of open meshes: flip the normal if it faces away.
    if (dot(n, v) < 0.0) {
        n = -n;
    }

    float3 Kd = input.color;

    // Ambient (night sky color instead of HW2.7's 0.2) + diffuse (same as HW2.7).
    float3 Ca = ambient * Kd;
    float n_dot_l = dot(n, l);
    float3 Cd = Kd * light_color * max(0.0, n_dot_l);

    // Specular: Blinn-Phong uses the half vector h.
    float3 Cs = float3(0.0);
    if (n_dot_l > 0.0) {
        float3 h = normalize(l + v);
        Cs = Ks * light_color * pow(max(0.0, dot(n, h)), exponent);
    }

    // Rim light: bright where the surface turns away from the camera.
    float3 Cr = rim * pow(1.0 - max(0.0, dot(n, v)), 3.0);

    return float4(Ca + Cd + Cs + Cr, 1.0);
}