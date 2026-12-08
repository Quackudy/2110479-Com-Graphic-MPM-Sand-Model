const float TWO_PI = 6.283185307179586;
const uint GridCount = 2u;
const int NodesPerAxis = 2;

float gridShift(uint grid) { return grid == 0 ? -0.25 : 0.25; }

// Find the lower corner and the two neighboring node weights along each axis.
void interpolation(vec3 position, uint grid, out ivec3 base, out mat2x3 weights) {
    vec3 xp = position / params.dx;
    float shift = gridShift(grid);
    base = ivec3(floor(xp - shift));
    vec3 d = xp - (vec3(base) + shift);
    vec3 lowerWeight = vec3(1) - d + sin(TWO_PI*d)/TWO_PI;
    weights = mat2x3(lowerWeight, vec3(1)-lowerWeight);
}
// Multiply the three axis weights to get the weight for a 3D node.
float kernelWeight(ivec3 o, mat2x3 w) {
    return w[o.x].x * w[o.y].y * w[o.z].z;
}

// Offsets in cell units keep the moment inverse well scaled on fine grids.
vec3 nodeOffset(vec3 position, ivec3 cell, uint grid) {
    return vec3(cell) + gridShift(grid) - position / params.dx;
}
// Build the weighted offset moment that scales the stress contribution in P2G.
mat3 inverseMoment(vec3 position) {
    mat3 D = mat3(0);
    for (uint g=0; g<GridCount; ++g) {
        ivec3 base; mat2x3 w;
        interpolation(position,g,base,w);
        for (int z=0;z<NodesPerAxis;++z) for (int y=0;y<NodesPerAxis;++y) for (int x=0;x<NodesPerAxis;++x) {
            ivec3 o=ivec3(x,y,z), cell=base+o;
            if (!validNode(cell)) continue;
            float weight=kernelWeight(o,w);
            vec3 r=nodeOffset(position,cell,g);
            D+=outerProduct(r,weight*r);
        }
    }
    return inverse(D/float(GridCount))/(params.dx*params.dx);
}
