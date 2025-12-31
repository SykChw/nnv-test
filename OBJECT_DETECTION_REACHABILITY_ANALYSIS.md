# Set-Based Reachability Analysis for Object Detection

## Overview

This document explains how set-based reachability analysis works for object detection, based on the changes made in commit `c83ff74` that extended ImageStar to support object detection networks. It also provides guidance on extending this technique to YOLO networks.

## Understanding the Changes in Commit c83ff74

The commit extended NNV (Neural Network Verification) to support object detection by adding:

1. **Misclassification checking** (`checkMisclassification`) - for verifying class predictions
2. **Mislocalization checking** (`checkMislocalization` and `check_overlap`) - for verifying bounding box predictions
3. **Regression verification** (`verify_robustness_regression`) - specialized verification for regression outputs
4. **Epsilon-bounded verification** (`intersectEpsilonBound`) - for checking if predictions stay within epsilon bounds

## How Set-Based Reachability Analysis Works for Object Detection

### 1. Core Concept: ImageStar Sets

**ImageStar** is a set representation that captures all possible images within a bounded perturbation. An ImageStar set is defined as:

```
S = {x | x = V[0] + α₁·V[1] + α₂·V[2] + ... + αₙ·V[n],
         where C·α ≤ d, pred_lb ≤ α ≤ pred_ub}
```

Where:
- `V[0]` is the center image (the original/clean image)
- `V[1]...V[n]` are generator matrices (representing possible perturbations)
- `α` are predicate variables constrained by `C·α ≤ d`
- `pred_lb` and `pred_ub` are lower/upper bounds on predicate variables

### 2. Reachability Analysis Process

The reachability analysis propagates the ImageStar set through the neural network:

```
Input ImageStar → Layer 1 → Layer 2 → ... → Output ImageStar
```

Each layer operation (convolution, pooling, activation, etc.) transforms the ImageStar set while preserving the set-based representation.

### 3. Object Detection Specific Extensions

#### A. Class Prediction Verification (`checkMisclassification`)

For object detection networks that output class predictions at specific grid locations and anchor boxes:

```matlab
function rb = checkMisclassification(obj, R, target)
    % target format: [scale, gridY, gridX, anchorIdx, classIdx]
    % R is a cell array of reachable sets for different scales
    
    for each target location:
        % Extract the class prediction set at (gridY, gridX, anchorIdx)
        outputSet = R{scale}.extractFromImageStar(gridY, gridX, anchorIdx, 6);
        
        % Verify that the correct class has the highest score
        rb = obj.checkRobust(outputSet, classIdx);
    end
end
```

**Note**: The `extractFromImageStar` method is called in the code but may need to be implemented. It should extract a Star set representing the values at a specific location in the ImageStar. Here's a suggested implementation:

```matlab
function S = extractFromImageStar(obj, gridY, gridX, anchorIdx, channelOffset)
    % Extract a Star set from ImageStar at specific location
    % gridY, gridX: grid cell coordinates
    % anchorIdx: anchor box index
    % channelOffset: offset in channels (e.g., 6 for class predictions)
    
    % Calculate the actual channel index based on anchor and offset
    % Assuming channels are organized as: [bbox(4) + objectness(1) + classes(n)]
    channel = (anchorIdx - 1) * (4 + 1 + numClasses) + channelOffset;
    
    % Extract the Star representation for this specific location
    % V matrix: [center, generator1, generator2, ...]
    V_extracted = zeros(1, obj.numPred + 1);
    for i = 1:(obj.numPred + 1)
        V_extracted(i) = obj.V(gridY, gridX, channel, i);
    end
    
    % Create a Star set from the extracted values
    S = Star(V_extracted, obj.C, obj.d, obj.pred_lb, obj.pred_ub);
end
```

**How it works:**
1. The reachable set `R` contains all possible network outputs for the input ImageStar
2. For each target detection (ground truth), extract the class prediction set at the specific grid/anchor location
3. Verify that the correct class index always has the maximum value in that set

#### B. Bounding Box Regression Verification (`checkMislocalization`)

For regression-based object detection (predicting bounding box coordinates):

```matlab
function is_overlap = check_overlap(obj, R, target, alpha, beta)
    % R is a Star set representing bounding box coordinates [x1, y1, x2, y2]
    % target is the ground truth bounding box
    % alpha, beta are overlap thresholds (e.g., 0.6 = 60% overlap required)
    
    % Extract predicted bounding box bounds
    V = reshape(R.V, 4, 2) * 300;  % Scale to image coordinates
    
    % Compute bounds for each coordinate
    x1p = [V(1,1) + R.pred_lb*V(1,2), V(1,1) + R.pred_ub*V(1,2)];
    y1p = [V(2,1) + R.pred_lb*V(2,2), V(2,1) + R.pred_ub*V(2,2)];
    x2p = [V(3,1) + R.pred_lb*V(3,2), V(3,1) + R.pred_ub*V(3,2)];
    y2p = [V(4,1) + R.pred_lb*V(4,2), V(4,1) + R.pred_ub*V(4,2)];
    
    % Check if all possible bounding boxes overlap sufficiently
    for all combinations of bounds:
        if overlap < threshold:
            return false
    end
end
```

**How it works:**
1. The network outputs bounding box coordinates as a Star set (not ImageStar, since it's a vector)
2. The Star set represents all possible bounding box predictions: `[x1, y1, x2, y2] = V[0] + α·V[1]`
3. For each possible value of α (within bounds), compute the predicted bounding box
4. Check if the intersection with the ground truth box meets the overlap threshold (IoU-based)

#### C. Epsilon-Bounded Verification (`intersectEpsilonBound`)

For verifying that predictions stay within epsilon of the ground truth:

```matlab
function S = intersectEpsilonBound(obj, x, epsilon)
    % Intersect the Star set with: |prediction - x| ≤ epsilon
    
    % Add constraints: x - epsilon ≤ prediction ≤ x + epsilon
    C1 = obj.V(:, 2);  % Generator vector
    d1 = x + epsilon - obj.V(:, 1);  % Upper bound constraint
    d2 = -x + epsilon + obj.V(:, 1);  % Lower bound constraint
    
    % Create new Star with additional constraints
    new_C = [obj.C; C1; -C1];
    new_d = [obj.d; d1; d2];
    S = Star(obj.V, new_C, new_d, obj.pred_lb, obj.pred_ub);
    
    % Check if the intersection is empty (property violated)
    if S.isEmptySet
        S = [];
    end
end
```

**How it works:**
1. Given a Star set representing a prediction and a target value `x` with tolerance `epsilon`
2. Add constraints that the prediction must be within `[x-epsilon, x+epsilon]`
3. If the intersection is empty, the property is violated (some inputs lead to predictions outside the tolerance)

### 4. Complete Verification Pipeline

```matlab
function result = verify_robustness_regression(obj, inputSet, reachOptions, target)
    % 1. Compute reachable set through the network
    R = obj.reach(inputSet, reachOptions);
    
    % 2. Check if bounding boxes are correctly localized
    result = obj.checkMislocalization(R, target);
end
```

## Extending to YOLO Networks

YOLO (You Only Look Once) networks have a specific architecture that requires additional considerations:

### YOLO Architecture Characteristics

1. **Grid-based predictions**: YOLO divides the image into a grid (e.g., 13×13, 26×26, 52×52)
2. **Multi-scale outputs**: YOLOv3+ uses multiple scales (3 scales typically)
3. **Output format**: For each grid cell and anchor, outputs:
   - Bounding box: `[tx, ty, tw, th]` (offsets) or `[x, y, w, h]` (absolute)
   - Objectness score: probability that the box contains an object
   - Class probabilities: `[p₁, p₂, ..., pₙ]` for n classes

### Implementation Steps for YOLO

#### Step 1: Parse YOLO Output Structure

YOLO outputs are typically structured as:
- Shape: `[batch, grid_h, grid_w, num_anchors, 5 + num_classes]`
  - 5 = [x, y, w, h, objectness]
  - num_classes = class probabilities

```matlab
function outputSets = parseYOLOOutput(R, gridSize, numAnchors, numClasses)
    % R is the reachable set (ImageStar) at the output layer
    % Extract sets for each grid cell and anchor
    
    outputSets = cell(gridSize(1), gridSize(2), numAnchors);
    
    for y = 1:gridSize(1)
        for x = 1:gridSize(2)
            for a = 1:numAnchors
                % Extract bounding box coordinates [x, y, w, h]
                bboxSet = R.extractFromImageStar(y, x, a, 1:4);
                
                % Extract objectness score
                objSet = R.extractFromImageStar(y, x, a, 5);
                
                % Extract class probabilities
                classSet = R.extractFromImageStar(y, x, a, 6:(5+numClasses));
                
                outputSets{y, x, a} = struct('bbox', bboxSet, ...
                                             'objectness', objSet, ...
                                             'classes', classSet);
            end
        end
    end
end
```

#### Step 2: Verify Object Detection Properties

```matlab
function rb = verifyYOLO(obj, R, targets, options)
    % targets: cell array of ground truth detections
    %   Each target: {gridY, gridX, anchorIdx, classIdx, bbox}
    
    % Parse YOLO output structure
    outputSets = parseYOLOOutput(R, options.gridSize, ...
                                 options.numAnchors, options.numClasses);
    
    rb = 1;
    
    for each target:
        gridY = target.gridY;
        gridX = target.gridX;
        anchorIdx = target.anchorIdx;
        classIdx = target.classIdx;
        bbox = target.bbox;
        
        % 1. Check objectness: should be high (> threshold)
        objSet = outputSets{gridY, gridX, anchorIdx}.objectness;
        if ~checkLowerBound(objSet, options.objectnessThreshold)
            rb = 0;
            return;
        end
        
        % 2. Check class prediction: correct class should have max score
        classSet = outputSets{gridY, gridX, anchorIdx}.classes;
        if ~checkMaxClass(classSet, classIdx)
            rb = 0;
            return;
        end
        
        % 3. Check bounding box localization
        bboxSet = outputSets{gridY, gridX, anchorIdx}.bbox;
        if ~checkBoundingBox(bboxSet, bbox, options.iouThreshold)
            rb = 0;
            return;
        end
    end
end
```

#### Step 3: Handle YOLO-Specific Operations

YOLO uses several operations that need special handling:

**A. Sigmoid activation** (for objectness and class probabilities):
- Already supported in NNV through activation layer reachability

**B. Exponential activation** (for width/height in some YOLO variants):
- Need to verify exponential reachability is implemented
- If not, may need to add over-approximation

**C. Anchor box decoding**:
```matlab
% YOLO typically predicts: tx, ty, tw, th (offsets)
% Decode to: x, y, w, h (absolute coordinates)
% x = (tx + gridX) * stride
% y = (ty + gridY) * stride  
% w = anchor_w * exp(tw)
% h = anchor_h * exp(th)
```

This decoding needs to be incorporated into the reachability analysis.

#### Step 4: Multi-Scale Handling

YOLOv3+ uses multiple scales. The current implementation already supports this:

```matlab
function rb = verifyYOLOMultiScale(obj, R_multi, targets, options)
    % R_multi is a cell array: {R_scale1, R_scale2, R_scale3}
    
    for each target:
        scale = target.scale;  % Which scale this detection belongs to
        R = R_multi{scale};
        
        % Verify using the appropriate scale's reachable set
        rb = verifyYOLO(obj, R, target, options);
    end
end
```

### Step 5: Implementation Checklist

1. **Add YOLO output parser**:
   - Extract sets for bbox, objectness, and classes from each grid/anchor location
   - Handle the specific output tensor structure

2. **Extend `checkMisclassification`**:
   - Already works for class predictions, but may need to handle objectness filtering
   - Only check classes where objectness > threshold

3. **Extend `checkMislocalization`**:
   - Handle YOLO's coordinate system (may be normalized or absolute)
   - Account for anchor box decoding if predictions are offsets
   - Use IoU (Intersection over Union) instead of simple overlap

4. **Add objectness verification**:
   ```matlab
   function rb = checkObjectness(obj, objSet, threshold)
       % Verify that objectness score is always > threshold
       [lb, ub] = objSet.getRange();
       rb = (lb > threshold);
   end
   ```

5. **Handle non-maximum suppression (NMS)**:
   - NMS is typically post-processing, not part of the network
   - For verification, you may want to verify properties before NMS
   - Or model NMS as constraints on the output set

### Example: Complete YOLO Verification

```matlab
function result = verifyYOLORobustness(nnvNet, inputImageStar, groundTruth, options)
    % Compute reachable set
    reachOptions = struct();
    reachOptions.reachMethod = 'approx-star';
    R = nnvNet.reach(inputImageStar, reachOptions);
    
    % For multi-scale YOLO, R might be a cell array
    if iscell(R)
        % Multi-scale YOLO
        result = verifyYOLOMultiScale(nnvNet, R, groundTruth, options);
    else
        % Single-scale YOLO
        result = verifyYOLO(nnvNet, R, groundTruth, options);
    end
end
```

## Key Differences: Classification vs. Object Detection

| Aspect | Classification | Object Detection |
|--------|---------------|------------------|
| **Output** | Single class probability vector | Multiple detections (bbox + class) |
| **Verification** | Check max class | Check class + location + objectness |
| **Set Structure** | Single output ImageStar | Grid-structured output ImageStar |
| **Properties** | Misclassification | Misclassification + Mislocalization |
| **Complexity** | O(classes) | O(grid_cells × anchors × classes) |

## Challenges and Solutions

### Challenge 1: Computational Complexity
**Problem**: Object detection has many more outputs than classification (grid × anchors × (bbox + classes))

**Solution**: 
- Use approximate reachability methods (`approx-star`)
- Focus verification on specific grid cells/anchors where objects are detected
- Use parallel processing for independent grid cells

### Challenge 2: Coordinate System Handling
**Problem**: YOLO may output normalized coordinates, offsets, or absolute coordinates

**Solution**:
- Add coordinate transformation layers to the reachability analysis
- Ensure proper scaling when comparing with ground truth

### Challenge 3: Post-Processing (NMS)
**Problem**: NMS is not differentiable and complicates verification

**Solution**:
- Verify properties before NMS (on raw network outputs)
- Or model NMS constraints as additional verification conditions

## Summary

The extension to object detection adds:
1. **Spatial awareness**: Verification at specific grid/anchor locations
2. **Multi-output verification**: Class + bounding box + objectness
3. **Overlap-based metrics**: IoU-based localization verification
4. **Epsilon-bounded checks**: Tolerance-based regression verification

For YOLO specifically, you need to:
1. Parse the grid-based output structure
2. Handle multi-scale outputs
3. Account for anchor box decoding
4. Verify objectness in addition to class and location
5. Potentially model NMS constraints

The existing framework provides a solid foundation - you mainly need to add YOLO-specific parsing and coordinate handling.

