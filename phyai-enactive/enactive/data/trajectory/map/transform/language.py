import json
import numpy as np

from enactive.data.trajectory.map.transform.base import InvertibleModalityTransform


class VLN_N1_InstructionTransform(InvertibleModalityTransform):
    """
    Transform to process VLN-N1 instruction data.
    """

    def apply(self, data: dict, **kwargs) -> dict:
        if not self.training: # do nothing in eval mode
            return data
        
        base_index = kwargs["base_index"]
        for key in self.apply_to:
            instructions = json.loads(data[key][0])
            
            sum_instruction = None
            # Extract summary instruction first
            for i, ins in enumerate(instructions):
                if "sum_instruction" in ins:
                    item = instructions.pop(i)
                    sum_instruction = item["sum_instruction"]
                    break
            
            selected_instruction = ""
            # 10% chance to select sum_instruction directly
            if sum_instruction is not None and np.random.rand() < 0.1:
                selected_instruction = sum_instruction
            else:
                found = False
                for ins in instructions:
                    # ================= 修改开始 =================
                    # 如果 ins 中不存在 sub_indexes，直接回退使用 sum_instruction
                    if "sub_indexes" not in ins:
                        selected_instruction = sum_instruction
                        found = True
                        break
                    # ================= 修改结束 =================

                    if ins["sub_indexes"][0] <= base_index <= ins["sub_indexes"][1]:
                        if np.random.rand() < 0.5:
                            selected_instruction = ins["sub_instruction"]
                        else:
                            selected_instruction = ins["revised_sub_instruction"]
                        found = True
                        break
                
                if not found:
                    if sum_instruction is not None:
                        selected_instruction = sum_instruction
                    elif len(instructions) > 0:
                        selected_instruction = instructions[-1]["sub_instruction"]

            data[key] = selected_instruction

        return data
    
    def unapply(self, data, **kwargs):
        return data