; Spec 15 §2 round-trip fixture (gfx1030): one or more lines per row and bullet. Text is LLVM 23.1.5 canonical form;
; `regen.py` assembles each line, disassembles it and requires identical text (the `oracle roundtrip` check).
; VINTRP
v_interp_p1_f32_e32 v1, v2, attr0.x
v_interp_p2_f32_e32 v1, v3, attr0.x
v_interp_mov_f32_e32 v1, p10, attr3.w
v_interp_mov_f32_e32 v4, p20, attr31.y
v_interp_mov_f32_e32 v255, p0, attr7.z
; EXP
exp pos0, v4, v3, v2, v1 done
exp mrt0, v0, v0, v1, v1 done compr vm
exp null, off, off, off, off done vm
exp mrtz, v1, off, v3, off
exp param31, v5, v6, v7, v8
exp prim, v2, off, off, off done
exp mrt7, off, off, v9, v9 compr
; VOP3P
v_pk_add_f16 v1, v2, v3 op_sel:[1,0] op_sel_hi:[0,1] neg_lo:[1,0] neg_hi:[0,1] clamp
v_pk_fma_f16 v1, v2, s3, 0x3c003800 op_sel:[0,0,1] op_sel_hi:[1,0,1]
v_pk_mul_lo_u16 v0, v1, 2
v_pk_mad_u16 v3, v4, v5, v6 clamp
v_pk_ashrrev_i16 v1, 1, v2
v_pk_max_f16 v1, 1.0, v2 neg_lo:[0,1]
v_dot2_f32_f16 v0, v1, v2, v3 neg_lo:[1,1,0]
v_dot4_u32_u8 v0, v1, v2, v3
v_fma_mix_f32 v0, -|v1|, v2, v3 op_sel_hi:[1,0,0]
v_fma_mixlo_f16 v0, v1, v2, v3 op_sel:[1,0,0] op_sel_hi:[1,1,1] clamp
v_fma_mixhi_f16 v5, v1, -v2, |v3| op_sel_hi:[0,1,0]
; DPP8
v_mov_b32_dpp v5, v1 dpp8:[1,1,3,3,5,5,7,7] fi:1
v_sub_f32_dpp v0, v1, v2 dpp8:[1,1,3,3,5,5,7,7]
v_add_co_ci_u32_dpp v1, vcc_lo, v2, v3, vcc_lo dpp8:[7,6,5,4,3,2,1,0]
v_cvt_f16_f32_dpp v1, v2 dpp8:[0,0,0,0,0,0,0,0] fi:1
; MIMG a16
image_sample v[0:3], v0, s[8:15], s[4:7] dmask:0xf dim:SQ_RSRC_IMG_2D a16
image_sample_l v[0:3], v[0:1], s[8:15], s[4:7] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY a16
image_sample_c_d_o v[0:3], v[0:6], s[8:15], s[4:7] dmask:0xf dim:SQ_RSRC_IMG_2D a16
image_sample_d_g16 v[0:3], v[0:2], s[8:15], s[4:7] dmask:0xf dim:SQ_RSRC_IMG_2D a16
image_load v[0:3], v[0:1], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_3D a16
image_load_mip v[0:1], v[0:1], s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_1D_ARRAY a16
image_store v[4:7], v[2:3], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D_MSAA_ARRAY unorm a16
image_atomic_add v4, v0, s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D glc a16
image_gather4_c_b_cl v[0:3], v[0:3], s[8:15], s[4:7] dmask:0x1 dim:SQ_RSRC_IMG_CUBE a16
image_get_resinfo v[0:3], v0, s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D a16
image_sample_c_d_cl_o v[0:3], [v10, v11, v12, v13, v14, v15, v16, v17, v18, v19], s[8:15], s[4:7] dmask:0xf dim:SQ_RSRC_IMG_3D a16
image_sample_b v[0:3], [v20, v21], s[8:15], s[4:7] dmask:0xf dim:SQ_RSRC_IMG_2D a16
image_sample_cl v0, [v1, v2], s[8:15], s[4:7] dmask:0x3 dim:SQ_RSRC_IMG_2D_ARRAY a16 d16
; BVH
image_bvh_intersect_ray v[4:7], v[9:19], s[4:7]
image_bvh64_intersect_ray v[4:7], v[9:20], s[4:7]
image_bvh_intersect_ray v[4:7], v[9:16], s[4:7] a16
image_bvh64_intersect_ray v[4:7], v[9:17], s[4:7] a16
image_bvh_intersect_ray v[4:7], [v50, v51, v52, v53, v54, v55, v56, v57, v58, v59, v60], s[4:7]
image_bvh64_intersect_ray v[4:7], [v50, v51, v52, v53, v54, v55, v56, v57, v58, v59, v60, v61], s[4:7]
image_bvh_intersect_ray v[4:7], [v50, v51, v46, v47, v48, v49, v2, v3], s[12:15] a16
image_bvh64_intersect_ray v[4:7], [v50, v51, v46, v47, v48, v49, v2, v3, v4], s[12:15] a16
