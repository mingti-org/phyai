"""Generator (DiT) pretraining data collator."""

import torch
import random
from typing import Any, Dict, List
from transformers import BatchFeature


class ConditionedGeneratorDataCollator:
    """
    Data collator for conditioned generator training.
    It handles the batching of nested BatchFeature structures produced by PrepareEnactiveDiTTransform.
    """
    def __init__(self, augment_goal_image: bool = True):
        self.augment_goal_image = augment_goal_image

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        # features is a list of dicts/BatchFeatures returned by the dataset
        # Each item has keys: 'goal', 'images', 'action_input'
        # And the values are tensors with batch dimension 1 (added by transform)
        
        batch_images = []
        batch_goal_point = []
        batch_goal_image = []
        batch_state = []
        batch_action = []
        batch_action_mask = []
        batch_embodiment_id = []
        
        for item in features:
            # Handle images
            # item['images'] shape: (1, T, C, H, W)
            batch_images.append(item['images'])
            
            # Handle goal
            goal = item['goal']
            if 'point' in goal:
                batch_goal_point.append(goal['point'])
            if 'image' in goal:
                # goal['image'] shape: (1, T_goal, C, H, W)
                batch_goal_image.append(goal['image'])
                
            # Handle action_input
            action_input = item['action_input']
            batch_state.append(action_input['state'])
            batch_action.append(action_input['action'])
            batch_action_mask.append(action_input['action_mask'])
            batch_embodiment_id.append(action_input['embodiment_id'])
            
        # Concatenate along batch dimension (dim 0)
        images = torch.cat(batch_images, dim=0)
        
        goal_dict = {}
        assert len(batch_goal_point) == len(features), "Mismatch in batch size for goal point"
        goal_dict['point'] = torch.cat(batch_goal_point, dim=0)
            
        
        assert len(batch_goal_image) == len(features), "Mismatch in batch size for goal image"
        
        if self.augment_goal_image:
            # Assume all images have the same T_goal initially
            first_img = batch_goal_image[0]
            T_goal = first_img.shape[1]
            
            # Select a fixed T_select for the entire batch
            T_select = random.randint(1, T_goal)
            
            processed_images = []
            
            for img in batch_goal_image: # img: (1, T_goal, C, H, W)
                curr_T = img.shape[1]
                
                if T_select == 1:
                    indices = [curr_T - 1]
                elif T_select == 2:
                    indices = [0, curr_T - 1]
                else:
                    # First and last
                    indices = [0, curr_T - 1]
                    # Sample T_select - 2 from 1 to T_goal - 2
                    middle_indices = list(range(1, curr_T - 1))
                    if len(middle_indices) >= T_select - 2:
                        selected_middle = random.sample(middle_indices, T_select - 2)
                        indices.extend(selected_middle)
                    indices.sort()
                
                # Select frames
                # img is (1, T, C, H, W)
                selected_img = img[:, indices] # (1, T_select, C, H, W)
                processed_images.append(selected_img)
            
            goal_dict['image'] = torch.cat(processed_images, dim=0) # (B, T_select, C, H, W)
        else:
            goal_dict['image'] = torch.cat(batch_goal_image, dim=0)
            
        goal = BatchFeature(goal_dict)
        
        action_input = BatchFeature({
            'state': torch.cat(batch_state, dim=0),
            'action': torch.cat(batch_action, dim=0),
            'action_mask': torch.cat(batch_action_mask, dim=0),
            'embodiment_id': torch.cat(batch_embodiment_id, dim=0)
        })
        
        return {
            'goal': goal,
            'images': images,
            'action_input': action_input
        }
