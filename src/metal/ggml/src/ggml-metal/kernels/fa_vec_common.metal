constant bool FC_flash_attn_ext_vec_has_mask  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 0)]];
constant bool FC_flash_attn_ext_vec_has_sinks [[function_constant(FC_FLASH_ATTN_EXT_VEC + 1)]];
constant bool FC_flash_attn_ext_vec_has_bias  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 2)]];
constant bool FC_flash_attn_ext_vec_has_scap  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 3)]];
constant bool FC_flash_attn_ext_vec_has_kvpad [[function_constant(FC_FLASH_ATTN_EXT_VEC + 4)]];

//constant float FC_flash_attn_ext_vec_scale         [[function_constant(FC_FLASH_ATTN_EXT_VEC + 10)]];
//constant float FC_flash_attn_ext_vec_max_bias      [[function_constant(FC_FLASH_ATTN_EXT_VEC + 11)]];
//constant float FC_flash_attn_ext_vec_logit_softcap [[function_constant(FC_FLASH_ATTN_EXT_VEC + 12)]];

constant int32_t FC_flash_attn_ext_vec_ns10 [[function_constant(FC_FLASH_ATTN_EXT_VEC + 20)]];
constant int32_t FC_flash_attn_ext_vec_ns20 [[function_constant(FC_FLASH_ATTN_EXT_VEC + 21)]];
constant int32_t FC_flash_attn_ext_vec_nsg  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 22)]];
constant int32_t FC_flash_attn_ext_vec_nwg  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 23)]];
constant bool    FC_flash_attn_ext_vec_has_sparse  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 5)]];
constant bool    FC_flash_attn_ext_vec_has_rows    [[function_constant(FC_FLASH_ATTN_EXT_VEC + 6)]];
constant bool    FC_flash_attn_ext_vec_gqa_fold    [[function_constant(FC_FLASH_ATTN_EXT_VEC + 7)]];
constant bool    FC_flash_attn_ext_vec_has_seal_mu [[function_constant(FC_FLASH_ATTN_EXT_VEC + 8)]];
constant bool    FC_flash_attn_ext_vec_has_splat_kv [[function_constant(FC_FLASH_ATTN_EXT_VEC + 9)]];

struct haro_splat_meta_mtl {
    int32_t splat_id;
    float   log_w;
};

struct haro_splat_var_u4_mtl {
    half    d;
    uint8_t qs[16];
};

// Admissible Fanout-16 Barnes-Hut Super-Splat Bounding Box (528 B/head, D=256)
struct haro_splat_bh_node_256_mtl {
    float  d_min;
    float  d_max;
    float  max_log_w;
    float  max_var_s;
    int8_t k_min_q[256];
    int8_t k_max_q[256];
};

template <typename q4_t, short DK4, short NE, short NL>
inline bool haro_splat_bh_check_256(
        device const char  * splat_bh,
        uint64_t             nb_sbh1,
        threadgroup const q4_t * sq4,
        int                  bh_id,
        short                tx,
        short                ty,
        float                q_norm2_bh,
        float                scale,
        float                mgf_scale,
        float                m0,
        float                bh_tau,
        thread int         & last_bh_id,
        thread bool        & last_bh_pruned) {
    if (bh_id != last_bh_id) {
        device const haro_splat_bh_node_256_mtl * pbh =
            (device const haro_splat_bh_node_256_mtl *) (splat_bh + (uint64_t) bh_id * nb_sbh1);
        float ub_qk = 0.0f;
        const float dmin = pbh->d_min;
        const float dmax = pbh->d_max;
        device const char4 * pmin4 = (device const char4 *) pbh->k_min_q;
        device const char4 * pmax4 = (device const char4 *) pbh->k_max_q;
        FOR_UNROLL (short ii = 0; ii < DK4/NL; ++ii) {
            const short i = ii*NL + tx;
            const float4 qv = (float4) sq4[i];
            const float4 mx = max(qv * (float4(pmin4[i]) * dmin), qv * (float4(pmax4[i]) * dmax));
            ub_qk += mx.x + mx.y + mx.z + mx.w;
        }
        if (NE == 1) {
            ub_qk = simd_sum(ub_qk);
        } else {
            if (NE <= 1) ub_qk += simd_shuffle_down(ub_qk, 16);
            if (NE <= 2) ub_qk += simd_shuffle_down(ub_qk,  8);
            if (NE <= 4) ub_qk += simd_shuffle_down(ub_qk,  4);
            if (NE <= 8) ub_qk += simd_shuffle_down(ub_qk,  2);
            if (NE <= 16) ub_qk += simd_shuffle_down(ub_qk, 1);
            ub_qk = simd_shuffle(ub_qk, NL*ty);
        }
        const float ub_mgf = clamp(mgf_scale * pbh->max_var_s * q_norm2_bh * (0.5f * scale * scale), 0.0f, 6.0f);
        const float ub_tot = ub_qk * scale + ub_mgf + pbh->max_log_w;
        last_bh_id = bh_id;
        last_bh_pruned = (ub_tot < m0 - bh_tau);
    }
    return last_bh_pruned;
}

inline float4 haro_splat_deq_var_4(device const haro_splat_var_u4_mtl * pvar, short i4, uint32_t is_u2) {
    if (is_u2 != 0u) {
        device const haro_splat_var_u4_mtl & blk = pvar[i4 >> 4];
        const uint8_t b = blk.qs[i4 & 15];
        const float d = (float) blk.d;
        return float4((float)(b & 3u), (float)((b >> 2) & 3u), (float)((b >> 4) & 3u), (float)((b >> 6) & 3u)) * d;
    }
    device const haro_splat_var_u4_mtl & blk = pvar[i4 >> 3];
    const short qoff = (i4 & 7) << 1;
    const uint8_t b0 = blk.qs[qoff + 0];
    const uint8_t b1 = blk.qs[qoff + 1];
    const float d = (float) blk.d;
    return float4((float)(b0 & 0x0Fu), (float)(b0 >> 4), (float)(b1 & 0x0Fu), (float)(b1 >> 4)) * d;
}
template<
    typename q_t,   // query types in shared memory
    typename k_t,   // key types in shared memory
    typename v_t,   // value types in shared memory
    typename qk_t,  // Q*K types
    typename s_t,   // soft-max types
    typename o_t,   // attention accumulation types
    typename kd4_t, // key type in device memory
    short nl_k,
    void (*deq_k_t4)(device const kd4_t *, short, thread typename value_type_4<k_t>::type &),
    typename vd4_t, // value type in device memory
    short nl_v,
    void (*deq_v_t4)(device const vd4_t *, short, thread typename value_type_4<v_t>::type &),
    short DK,       // K head size
    short DV,       // V head size
    short NE = 4,   // head elements per thread
    short Q  = OP_FLASH_ATTN_EXT_VEC_NQPSG,  // queries per threadgroup
    short C  = OP_FLASH_ATTN_EXT_VEC_NCPSG>  // cache items per threadgroup

kernel void kernel_flash_attn_ext_vec(
        constant ggml_metal_kargs_flash_attn_ext_vec & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * pad,
        device       char * dst,
        device const char * idx,
        device const char * mu_k,
        device const char * mu_v,
        device const char * splat_var,
        device const char * splat_meta,
        device const char * splat_bh,
        threadgroup  half * shmem_f16 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    using q4_t = typename value_type_4<q_t>::type;
    using k4_t = typename value_type_4<k_t>::type;
    using v4_t = typename value_type_4<v_t>::type;
    using s4_t = typename value_type_4<s_t>::type;
    using o4_t = typename value_type_4<o_t>::type;

    static_assert(DK % 32 == 0, "DK must be divisible by 32");
    static_assert(DV % 32 == 0, "DV must be divisible by 32");

#define NWG  (FC_flash_attn_ext_vec_nwg)
#define NSG  (FC_flash_attn_ext_vec_nsg)

#define NS10 (FC_flash_attn_ext_vec_ns10)
#define NS20 (FC_flash_attn_ext_vec_ns20)

    const short iwg = tgpig[2]%NWG;

    const ushort iq3 = tgpig[2]/NWG;
    const ushort iq2 = tgpig[1];
    const ushort iq1 = tgpig[0];

    constexpr short DK4 = DK/4;
    constexpr short DV4 = DV/4;

    constexpr short PK  = PAD2(DK, 128);
    constexpr short PK4 = PK/4;

    constexpr short PV  = PAD2(DV, 128);
    constexpr short PV4 = PV/4;

    constexpr short NW  = N_SIMDWIDTH;
    constexpr short NL  = NW/NE; // note: this can be adjusted to support different head sizes and simdgroup work loads
    constexpr short SH  = 4*Q*C; // shared memory per simdgroup

    const int SMEM_Q = Q*NSG*PK;
    const int SMEM_S = NSG*SH;
    const int SMEM_O = 2*NSG*Q*PV;
    const int SMEM   = SMEM_Q + SMEM_S + SMEM_O;

    static_assert(DK4 % NL == 0, "DK4 must be divisible by NL");
    static_assert(DV4 % NL == 0, "DV4 must be divisible by NL");

    threadgroup q4_t  * sq4 = (threadgroup q4_t  *) shmem_f16; // holds the query data
    threadgroup s_t   * ss  = (threadgroup s_t   *) (shmem_f16 + SMEM_Q + sgitg*SH); // scratch buffer for attention
    threadgroup s4_t  * ss4 = (threadgroup s4_t  *) (shmem_f16 + SMEM_Q + sgitg*SH); // same as above but in s4_t
    threadgroup half  * sm  = (threadgroup half  *) (shmem_f16 + SMEM_Q + sgitg*SH + 2*Q*C); // scratch buffer for mask
    threadgroup o4_t  * so4 = (threadgroup o4_t  *) (shmem_f16 + SMEM_Q + SMEM_S + 2*sgitg*Q*PV); // scratch buffer for the results

    // sparse indices for the current block
    // note: with kv_rows, the buffer holds the row list of the current slice instead
    threadgroup int * spidx = (FC_flash_attn_ext_vec_has_sparse || FC_flash_attn_ext_vec_has_rows)
        ? (threadgroup int *) (shmem_f16 + SMEM) + sgitg*C
        : nullptr;

    // store the result for all queries in shared memory (the O matrix from the paper)
    so4 += tiisg;

    {
        q += iq1*Q*args.nb01 + iq2*args.nb02 + iq3*args.nb03;

        const short ikv2 = iq2/(args.ne02/args.ne_12_2);
        const short ikv3 = iq3/(args.ne03/args.ne_12_3);

        k += ikv2*args.nb12 + ikv3*args.nb13;
        v += ikv2*args.nb22 + ikv3*args.nb23;

        if (FC_flash_attn_ext_vec_has_seal_mu) {
            mu_k += ikv2*args.nb_muk2 + ikv3*args.nb_muk3;
            mu_v += ikv2*args.nb_muv2 + ikv3*args.nb_muv3;
        }
        if (FC_flash_attn_ext_vec_has_splat_kv) {
            splat_var += ikv2*args.nb_svar2;
            splat_bh  += ikv2*args.nb_sbh2;
        }
    }

    // load Q query rows to shared memory
    {
        for (short qq = 0; qq < Q; ++qq) {
            const int iq1_q = iq1*Q + qq;
            device const float4 * q4 = (device const float4 *) ((device const char *) q + qq*args.nb01);
            if (iq1_q < args.ne01) {
                for (short i = tiisg; i < PK4; i += NW) {
                    if (i < DK4) {
                        sq4[qq*PK4 + i] = (q4_t) q4[i];
                    } else {
                        sq4[qq*PK4 + i] = (q4_t) ((float4) 0.0f);
                    }
                }
            } else {
                for (short i = tiisg; i < PK4; i += NW) {
                    sq4[qq*PK4 + i] = (q4_t) ((float4) 0.0f);
                }
            }
        }
    }

    // zero out so
    if ((DV4/NL % NW == 0) || tiisg < NL) {
        for (short qq = 0; qq < Q; ++qq) {
            for (short i = 0; i < DV4/NL; ++i) {
                so4[qq*DV4 + i*NL] = (o4_t) 0.0f;
            }
        }
    }

    // zero out shared memory SH
    for (short i = tiisg; i < SH/4; i += NW) {
        ss4[i] = (s4_t) 0.0f;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        float S[Q];
        float M[Q];
        FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
            S[qq] = 0.0f;
            M[qq] = -FLT_MAX/2;
        }

        // Precompute ||q||_2^2 for admissible Barnes-Hut MGF upper bound (Q==1, DK==256, all NE)
        float q_norm2_bh = 0.0f;
        int   last_bh_id = -1;
        bool  last_bh_pruned = false;
        if (FC_flash_attn_ext_vec_has_splat_kv && DK == 256 && Q == 1 && args.splat_bh_n_nodes > 0) {
            for (short i = tiisg; i < DK4; i += NW) {
                const float4 qv = (float4) sq4[i];
                q_norm2_bh += dot(qv, qv);
            }
            q_norm2_bh = simd_sum(q_norm2_bh);
        }

        // thread indices inside the simdgroup
        const short tx = tiisg%NL;
        const short ty = tiisg/NL;

        // pointer to the mask
        device const half * pm_base = (device const half *) (mask + iq1*Q*args.nb31 + (iq2%args.ne32)*args.nb32 + (iq3%args.ne33)*args.nb33);

        // sparse indices: the list of finite mask entries per query row
        // the sparse path requires Q == 1 (enforced by the host)
        device const int * pidx = nullptr;
        if (FC_flash_attn_ext_vec_has_sparse) {
            pidx = (device const int *) idx +
                ((int64_t)(iq3%args.ne33)*args.ne32 + (iq2%args.ne32))*args.ne31*args.n_kv_max_padded + (iq1%args.ne31)*args.n_kv_max_padded;
        }

        // K/V row list of the current slice (ggml_flash_attn_ext_rows)
        // with kv_rows, the loop below runs over the mask columns (args.ne11) and the K/V cache rows
        // are read indirectly through the list. negative entries are padding, their mask is -INF
        device const int * rows_list = FC_flash_attn_ext_vec_has_rows ?
            (device const int *) idx + (int64_t)(iq3%args.ne33)*args.ne11 : nullptr;

        float slope = 1.0f;

        // ALiBi
        if (FC_flash_attn_ext_vec_has_bias) {
            const short h = iq2;

            const float base = h < args.n_head_log2 ? args.m0 : args.m1;
            const short exph = h < args.n_head_log2 ? h + 1 : 2*(h - args.n_head_log2) + 1;

            slope = pow(base, exph);
        }

        // loop over the KV cache
        // each simdgroup handles blocks of Q rows and C columns
        for (int ic0 = iwg*NSG + sgitg; ; ic0 += NWG*NSG) {
            int ic = ic0*C;
            if (ic >= args.ne11) {
                break;
            }
            const int ic_orig = ic;

            device const half * pm[Q];
            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                // padded query rows clamp to row 0 of the mask to avoid OOB; their scores
                // are forced to -inf below, so the values never affect the result.
                pm[qq] = pm_base + ((iq1*Q + qq) < args.ne01 ? qq*(args.nb31/sizeof(half)) : -iq1*Q*(args.nb31/sizeof(half)));
            }

            // the last partial chunk uses the pad buffer as source
            const bool use_pad = FC_flash_attn_ext_vec_has_kvpad && ic + C > args.ne11;

            if (use_pad) {
                k    = pad;
                v    = k + args.nb11*C*args.ne_12_2*args.ne_12_3;
                mask = v + args.nb21*C*args.ne_12_2*args.ne_12_3;

                const short ikv2 = iq2/(args.ne02/args.ne_12_2);
                const short ikv3 = iq3/(args.ne03/args.ne_12_3);

                k += (ikv2 + ikv3*args.ne_12_2)*args.nb11*C;
                v += (ikv2 + ikv3*args.ne_12_2)*args.nb21*C;

                if (!FC_flash_attn_ext_vec_has_mask) {
                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                        if (ic + tiisg >= args.ne11) {
                            sm[qq*C + tiisg] = -MAXHALF;
                        }
                    }
                } else {
                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                        pm[qq] = (device const half *) (mask) +
                            ((iq1*Q + qq)%args.ne31)*C +
                            (iq2%args.ne32)*(C*args.ne31) +
                            (iq3%args.ne33)*(C*args.ne31*args.ne32);
                    }
                }

                ic = 0;
            }

            // load the KV row indices for the current block into shared memory
            // note: with kv_rows the pad buffer holds the gathered rows in column order, so no list is needed
            if (FC_flash_attn_ext_vec_has_sparse || (FC_flash_attn_ext_vec_has_rows && !use_pad)) {
                FOR_UNROLL (short ii = 0; ii < C/NW; ++ii) {
                    const short i = ii*NW + tiisg;

                    spidx[i] = FC_flash_attn_ext_vec_has_rows ? rows_list[ic + i] : pidx[ic + i];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (FC_flash_attn_ext_vec_has_mask) {
                if (FC_flash_attn_ext_vec_has_sparse) {
                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                        const int i11 = spidx[tiisg];
                        if ((iq1*Q + qq) < args.ne01 && i11 >= 0) {
                            sm[qq*C + tiisg] = pm[qq][i11];
                        } else {
                            sm[qq*C + tiisg] = -MAXHALF;
                        }
                    }
                } else if (FC_flash_attn_ext_vec_has_rows) {
                    // the mask is compact: column ic maps to cache row spidx[tiisg]
                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                        if ((iq1*Q + qq) < args.ne01) {
                            sm[qq*C + tiisg] = pm[qq][ic + tiisg];
                        } else {
                            sm[qq*C + tiisg] = -MAXHALF;
                        }
                    }
                } else {
                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                        if ((iq1*Q + qq) < args.ne01) {
                            sm[qq*C + tiisg] = pm[qq][ic + tiisg];
                        } else {
                            sm[qq*C + tiisg] = -MAXHALF;
                        }
                    }
                }
            } else {
                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    if ((iq1*Q + qq) >= args.ne01) {
                        sm[qq*C + tiisg] = -MAXHALF;
                    }
                }
            }

            // skip -INF mask
            {
                bool any_finite = false;
                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    if (simd_max(sm[qq*C + tiisg]) > -MAXHALF) {
                        any_finite = true;
                    }
                }
                if (!any_finite) {
                    continue;
                }
            }

            // Q*K^T
            {
                device      const k4_t * pk4 = nullptr;

                if (!FC_flash_attn_ext_vec_has_sparse && !FC_flash_attn_ext_vec_has_rows) {
                    pk4 = (device const k4_t *) (k + ic*args.nb11);

                    pk4 += ty*NS10/4 + tx;
                }

                qk_t mqk[Q][C/NE];
                float mgf_bias[Q][C/NE];
                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
                        mqk[qq][cc] = 0.0f;
                        mgf_bias[qq][cc] = 0.0f;
                    }
                }

                // each simdgroup processes Q queries and NE (NW/NL) cache elements
                FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
                    float mgf_acc[Q];
                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                        mgf_acc[qq] = 0.0f;
                    }
                    int splat_id_cc = -1;
                    float splat_lw_cc = 0.0f;
                    bool bh_pruned_cc = false;
                    if (FC_flash_attn_ext_vec_has_sparse || FC_flash_attn_ext_vec_has_rows) {
                        // the KV rows are gathered from the index list; -1 entries are padding
                        const int i11 = (FC_flash_attn_ext_vec_has_rows && use_pad) ? (ic + NE*cc + ty) : spidx[NE*cc + ty];
                        if (i11 >= 0) {
                            const int row_k_sp = (FC_flash_attn_ext_vec_has_rows && use_pad) ? rows_list[ic_orig + NE*cc + ty] : i11;
                            device const haro_splat_var_u4_mtl * pvar_sp = nullptr;
                            if (FC_flash_attn_ext_vec_has_splat_kv && row_k_sp >= 0 && row_k_sp < args.splat_n_cells) {
                                const haro_splat_meta_mtl smeta = ((device const haro_splat_meta_mtl *) splat_meta)[row_k_sp];
                                splat_id_cc = smeta.splat_id;
                                splat_lw_cc = smeta.log_w;
                                if (DK == 256 && Q == 1 && args.splat_bh_n_nodes > 0 && splat_id_cc >= 0 && M[0] > -1.0e10f && (splat_id_cc >> 4) < args.splat_bh_n_nodes) {
                                    bh_pruned_cc = haro_splat_bh_check_256<q4_t, DK4, NE, NL>(splat_bh, args.nb_sbh1, sq4, splat_id_cc >> 4, tx, ty, q_norm2_bh, args.scale, args.splat_mgf_scale, M[0], args.splat_bh_tau, last_bh_id, last_bh_pruned);
                                }
                                if (splat_id_cc >= 0 && !bh_pruned_cc) {
                                    pvar_sp = (device const haro_splat_var_u4_mtl *) (splat_var + (uint64_t) splat_id_cc * args.nb_svar1);
                                }
                            }
                            if (bh_pruned_cc) {
                                mqk[0][cc] = (qk_t) -1.0e5f;
                            } else if (is_same<kd4_t, k4_t>::value) {
                                device const k4_t * pk4s = (device const k4_t *) (k + i11*args.nb11) + tx;
                                FOR_UNROLL (short ii = 0; ii < DK4/NL; ++ii) {
                                    const short i = ii*NL + tx;
                                    const k4_t k_elem = pk4s[ii*NL];
                                    const float4 v4 = (FC_flash_attn_ext_vec_has_splat_kv && pvar_sp != nullptr)
                                        ? haro_splat_deq_var_4(pvar_sp, i, args.splat_var_u2) : float4(0.0f);
                                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                        const float4 qv = (float4) sq4[qq*PK4 + i];
                                        mqk[qq][cc] += dot((float4) k_elem, qv);
                                        if (FC_flash_attn_ext_vec_has_splat_kv && pvar_sp != nullptr) {
                                            mgf_acc[qq] += dot(qv * qv, v4);
                                        }
                                    }
                                }
                            } else {
                                device const kd4_t * pk = (device const kd4_t *) (k + i11*args.nb11);
                                const int row_k = row_k_sp;
                                device const half4 * pmuk = (FC_flash_attn_ext_vec_has_seal_mu && args.has_seal_k && row_k >= (int) args.seal_sink_tokens)
                                    ? (device const half4 *) (mu_k + ((uint32_t) row_k >> args.seal_shift)*args.nb_muk1)
                                    : nullptr;

                                k4_t mk;

                                FOR_UNROLL (short ii = 0; ii < DK4/NL; ++ii) {
                                    const short i = ii*NL + tx;

                                    deq_k_t4(pk + i/nl_k, i%nl_k, mk);
                                    if (FC_flash_attn_ext_vec_has_seal_mu && pmuk != nullptr) {
                                        mk = (k4_t) ((float4) mk + (float4) pmuk[i]);
                                    }
                                    const float4 v4 = (FC_flash_attn_ext_vec_has_splat_kv && pvar_sp != nullptr)
                                        ? haro_splat_deq_var_4(pvar_sp, i, args.splat_var_u2) : float4(0.0f);

                                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                        const float4 qv = (float4) sq4[qq*PK4 + i];
                                        mqk[qq][cc] += dot((float4) mk, qv);
                                        if (FC_flash_attn_ext_vec_has_splat_kv && pvar_sp != nullptr) {
                                            mgf_acc[qq] += dot(qv * qv, v4);
                                        }
                                    }
                                }
                            }
                        }
                    } else if (is_same<kd4_t, k4_t>::value) {
                        const int row_k = ic_orig + NE*cc + ty;
                        device const haro_splat_var_u4_mtl * pvar_dn = nullptr;
                        if (FC_flash_attn_ext_vec_has_splat_kv && row_k >= 0 && row_k < args.splat_n_cells) {
                            const haro_splat_meta_mtl smeta = ((device const haro_splat_meta_mtl *) splat_meta)[row_k];
                            splat_id_cc = smeta.splat_id;
                            splat_lw_cc = smeta.log_w;
                            if (DK == 256 && Q == 1 && args.splat_bh_n_nodes > 0 && splat_id_cc >= 0 && M[0] > -1.0e10f && (splat_id_cc >> 4) < args.splat_bh_n_nodes) {
                                bh_pruned_cc = haro_splat_bh_check_256<q4_t, DK4, NE, NL>(splat_bh, args.nb_sbh1, sq4, splat_id_cc >> 4, tx, ty, q_norm2_bh, args.scale, args.splat_mgf_scale, M[0], args.splat_bh_tau, last_bh_id, last_bh_pruned);
                            }
                            if (splat_id_cc >= 0 && !bh_pruned_cc) {
                                pvar_dn = (device const haro_splat_var_u4_mtl *) (splat_var + (uint64_t) splat_id_cc * args.nb_svar1);
                            }
                        }
                        if (bh_pruned_cc) {
                            mqk[0][cc] = (qk_t) -1.0e5f;
                        } else {
                        FOR_UNROLL (short ii = 0; ii < DK4/NL; ++ii) {
                            const short i = ii*NL + tx;
                            const k4_t k_elem = pk4[cc*NE*NS10/4 + ii*NL];
                            const float4 v4 = (FC_flash_attn_ext_vec_has_splat_kv && pvar_dn != nullptr)
                                ? haro_splat_deq_var_4(pvar_dn, i, args.splat_var_u2) : float4(0.0f);
                            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                const float4 qv = (float4) sq4[qq*PK4 + i];
                                mqk[qq][cc] += dot((float4) k_elem, qv);
                                if (FC_flash_attn_ext_vec_has_splat_kv && pvar_dn != nullptr) {
                                    mgf_acc[qq] += dot(qv * qv, v4);
                                }
                            }
                        }
                        }
                    } else {
                        device const kd4_t * pk = (device const kd4_t *) (k + ((ic + NE*cc + ty)*args.nb11));
                        const int row_k = ic_orig + NE*cc + ty;
                        device const half4 * pmuk = (FC_flash_attn_ext_vec_has_seal_mu && args.has_seal_k && row_k >= (int) args.seal_sink_tokens && row_k < args.ne11)
                            ? (device const half4 *) (mu_k + ((uint32_t) row_k >> args.seal_shift)*args.nb_muk1)
                            : nullptr;
                        device const haro_splat_var_u4_mtl * pvar_dn = nullptr;
                        if (FC_flash_attn_ext_vec_has_splat_kv && row_k >= 0 && row_k < args.splat_n_cells) {
                            const haro_splat_meta_mtl smeta = ((device const haro_splat_meta_mtl *) splat_meta)[row_k];
                            splat_id_cc = smeta.splat_id;
                            splat_lw_cc = smeta.log_w;
                            if (DK == 256 && Q == 1 && args.splat_bh_n_nodes > 0 && splat_id_cc >= 0 && M[0] > -1.0e10f && (splat_id_cc >> 4) < args.splat_bh_n_nodes) {
                                bh_pruned_cc = haro_splat_bh_check_256<q4_t, DK4, NE, NL>(splat_bh, args.nb_sbh1, sq4, splat_id_cc >> 4, tx, ty, q_norm2_bh, args.scale, args.splat_mgf_scale, M[0], args.splat_bh_tau, last_bh_id, last_bh_pruned);
                            }
                            if (splat_id_cc >= 0 && !bh_pruned_cc) {
                                pvar_dn = (device const haro_splat_var_u4_mtl *) (splat_var + (uint64_t) splat_id_cc * args.nb_svar1);
                            }
                        }

                        if (bh_pruned_cc) {
                            mqk[0][cc] = (qk_t) -1.0e5f;
                        } else {
                        k4_t mk;

                        FOR_UNROLL (short ii = 0; ii < DK4/NL; ++ii) {
                            const short i = ii*NL + tx;

                            deq_k_t4(pk + i/nl_k, i%nl_k, mk);
                            if (FC_flash_attn_ext_vec_has_seal_mu && pmuk != nullptr) {
                                mk = (k4_t) ((float4) mk + (float4) pmuk[i]);
                            }
                            const float4 v4 = (FC_flash_attn_ext_vec_has_splat_kv && pvar_dn != nullptr)
                                ? haro_splat_deq_var_4(pvar_dn, i, args.splat_var_u2) : float4(0.0f);

                            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                const float4 qv = (float4) sq4[qq*PK4 + i];
                                mqk[qq][cc] += dot((float4) mk, qv);
                                if (FC_flash_attn_ext_vec_has_splat_kv && pvar_dn != nullptr) {
                                    mgf_acc[qq] += dot(qv * qv, v4);
                                }
                            }
                        }
                        }
                    }

                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                        if (bh_pruned_cc) {
                            mgf_bias[qq][cc] = 0.0f;
                            continue;
                        }
                        if (NE == 1) {
                            mqk[qq][cc] = simd_sum(mqk[qq][cc]);
                            if (FC_flash_attn_ext_vec_has_splat_kv && splat_id_cc >= 0) {
                                mgf_acc[qq] = simd_sum(mgf_acc[qq]);
                            }
                        } else {
                            // simdgroup reduce (NE = 4)
                            if (NE <= 1) {
                                mqk[qq][cc] += simd_shuffle_down(mqk[qq][cc], 16);
                                if (FC_flash_attn_ext_vec_has_splat_kv) mgf_acc[qq] += simd_shuffle_down(mgf_acc[qq], 16);
                            }
                            if (NE <= 2) {
                                mqk[qq][cc] += simd_shuffle_down(mqk[qq][cc],  8);
                                if (FC_flash_attn_ext_vec_has_splat_kv) mgf_acc[qq] += simd_shuffle_down(mgf_acc[qq],  8);
                            }
                            if (NE <= 4) {
                                mqk[qq][cc] += simd_shuffle_down(mqk[qq][cc],  4);
                                if (FC_flash_attn_ext_vec_has_splat_kv) mgf_acc[qq] += simd_shuffle_down(mgf_acc[qq],  4);
                            }
                            if (NE <= 8) {
                                mqk[qq][cc] += simd_shuffle_down(mqk[qq][cc],  2);
                                if (FC_flash_attn_ext_vec_has_splat_kv) mgf_acc[qq] += simd_shuffle_down(mgf_acc[qq],  2);
                            }
                            if (NE <= 16) {
                                mqk[qq][cc] += simd_shuffle_down(mqk[qq][cc],  1);
                                if (FC_flash_attn_ext_vec_has_splat_kv) mgf_acc[qq] += simd_shuffle_down(mgf_acc[qq],  1);
                            }

                            // broadcast
                            mqk[qq][cc] = simd_shuffle(mqk[qq][cc], NL*ty);
                            if (FC_flash_attn_ext_vec_has_splat_kv) {
                                mgf_acc[qq] = simd_shuffle(mgf_acc[qq], NL*ty);
                            }
                        }
                        if (FC_flash_attn_ext_vec_has_splat_kv && splat_id_cc >= 0) {
                            const float mgf = clamp(args.splat_mgf_scale * mgf_acc[qq] * (0.5f * args.scale * args.scale), 0.0f, 6.0f);
                            mgf_bias[qq][cc] = mgf + splat_lw_cc;
                        }
                    }
                }

                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    const float sb = (FC_flash_attn_ext_vec_has_splat_kv && (!FC_flash_attn_ext_vec_has_mask || sm[qq*C + NE*tx + ty] > (half)(-30000.0h)))
                        ? mgf_bias[qq][tx] : 0.0f;
                    if (FC_flash_attn_ext_vec_has_mask &&
                       !FC_flash_attn_ext_vec_has_scap &&
                       !FC_flash_attn_ext_vec_has_bias) {
                        ss[qq*C + NE*tx + ty] = fma(mqk[qq][tx], args.scale, (qk_t) sm[qq*C + NE*tx + ty]) + (qk_t) sb;
                    } else {
                        mqk[qq][tx] *= args.scale;

                        if (FC_flash_attn_ext_vec_has_scap) {
                            mqk[qq][tx] = args.logit_softcap*precise::tanh(mqk[qq][tx]);
                        }

                        if (FC_flash_attn_ext_vec_has_bias) {
                            mqk[qq][tx] += (qk_t) sm[qq*C + NE*tx + ty]*slope;
                        } else {
                            mqk[qq][tx] += (qk_t) sm[qq*C + NE*tx + ty];
                        }

                        ss[qq*C + NE*tx + ty] = mqk[qq][tx] + (qk_t) sb;
                    }
                }
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);

            // online softmax
            {
                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    const float m = M[qq];
                    const float s = ss[qq*C + tiisg];

                    M[qq] = simd_max(max(M[qq], s));

                    const float ms = exp(m - M[qq]);
                    const float vs = exp(s - M[qq]);

                    S[qq] = S[qq]*ms + simd_sum(vs);

                    // the P matrix from the paper (Q rows, C columns)
                    ss[qq*C + tiisg] = vs;

                    // O = diag(ms)*O
                    if ((DV4/NL % NW == 0) || ty == 0) {
                        FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                            so4[qq*DV4 + ii*NL] *= ms;
                        }
                    }
                }
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);

            // O = O + (Q*K^T)*V
            {
                o4_t lo[Q][DV4/NL];
                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                        lo[qq][ii] = 0.0f;
                    }
                }

                if (FC_flash_attn_ext_vec_has_sparse || FC_flash_attn_ext_vec_has_rows) {
                    FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
                        // the KV rows are gathered from the index list; -1 entries are padding
                        const int i11 = (FC_flash_attn_ext_vec_has_rows && use_pad) ? (ic + NE*cc + ty) : spidx[NE*cc + ty];
                        if (i11 >= 0) {
                            if (is_same<vd4_t, v4_t>::value) {
                                device const v4_t * pv4 = (device const v4_t *) (v + i11*args.nb21);

                                pv4 += tx;

                                FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                                    const v4_t v_elem = pv4[ii*NL];
                                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                        lo[qq][ii] += o4_t(float4(v_elem)*float4(ss[qq*C + cc*NE + ty]));
                                    }
                                }
                            } else {
                                device const vd4_t * pv4 = (device const vd4_t *) (v + i11*args.nb21);
                                const int row_v = (FC_flash_attn_ext_vec_has_rows && use_pad) ? rows_list[ic_orig + NE*cc + ty] : i11;
                                device const half4 * pmuv = (FC_flash_attn_ext_vec_has_seal_mu && args.has_seal_v && row_v >= (int) args.seal_sink_tokens)
                                    ? (device const half4 *) (mu_v + ((uint32_t) row_v >> args.seal_shift)*args.nb_muv1)
                                    : nullptr;

                                FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                                    const short i = ii*NL + tx;

                                    v4_t mv;

                                    deq_v_t4(pv4 + i/nl_v, i%nl_v, mv);
                                    if (FC_flash_attn_ext_vec_has_seal_mu && pmuv != nullptr) {
                                        mv = (v4_t) ((float4) mv + (float4) pmuv[i]);
                                    }

                                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                        lo[qq][ii] += o4_t(float4(mv)*float4(ss[qq*C + cc*NE + ty]));
                                    }
                                }
                            }
                        }
                    }
                } else if (is_same<vd4_t, v4_t>::value) {
                    device const v4_t * pv4 = (device const v4_t *) (v + ic*args.nb21);

                    pv4 += ty*NS20/4 + tx;

                    FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
                        FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                            const v4_t v_elem = pv4[cc*NE*NS20/4 + ii*NL];
                            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                lo[qq][ii] += o4_t(float4(v_elem)*float4(ss[qq*C + cc*NE + ty]));
                            }
                        }
                    }
                } else {
                    FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
                        device const vd4_t * pv4 = (device const vd4_t *) (v + ((ic + NE*cc + ty)*args.nb21));
                        const int row_v = ic_orig + NE*cc + ty;
                        device const half4 * pmuv = (FC_flash_attn_ext_vec_has_seal_mu && args.has_seal_v && row_v >= (int) args.seal_sink_tokens && row_v < args.ne11)
                            ? (device const half4 *) (mu_v + ((uint32_t) row_v >> args.seal_shift)*args.nb_muv1)
                            : nullptr;

                        FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                            const short i = ii*NL + tx;

                            v4_t mv;
                            deq_v_t4(pv4 + i/nl_v, i%nl_v, mv);
                            if (FC_flash_attn_ext_vec_has_seal_mu && pmuv != nullptr) {
                                mv = (v4_t) ((float4) mv + (float4) pmuv[i]);
                            }

                            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                lo[qq][ii] += o4_t(float4(mv)*float4(ss[qq*C + NE*cc + ty]));
                            }
                        }
                    }
                }

                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                        if (NE > 1) {
                            lo[qq][ii][0] += simd_shuffle_down(lo[qq][ii][0], 16);
                            lo[qq][ii][1] += simd_shuffle_down(lo[qq][ii][1], 16);
                            lo[qq][ii][2] += simd_shuffle_down(lo[qq][ii][2], 16);
                            lo[qq][ii][3] += simd_shuffle_down(lo[qq][ii][3], 16);
                        }

                        if (NE > 2) {
                            lo[qq][ii][0] += simd_shuffle_down(lo[qq][ii][0],  8);
                            lo[qq][ii][1] += simd_shuffle_down(lo[qq][ii][1],  8);
                            lo[qq][ii][2] += simd_shuffle_down(lo[qq][ii][2],  8);
                            lo[qq][ii][3] += simd_shuffle_down(lo[qq][ii][3],  8);
                        }

                        if (NE > 4) {
                            lo[qq][ii][0] += simd_shuffle_down(lo[qq][ii][0],  4);
                            lo[qq][ii][1] += simd_shuffle_down(lo[qq][ii][1],  4);
                            lo[qq][ii][2] += simd_shuffle_down(lo[qq][ii][2],  4);
                            lo[qq][ii][3] += simd_shuffle_down(lo[qq][ii][3],  4);
                        }

                        if (NE > 8) {
                            lo[qq][ii][0] += simd_shuffle_down(lo[qq][ii][0],  2);
                            lo[qq][ii][1] += simd_shuffle_down(lo[qq][ii][1],  2);
                            lo[qq][ii][2] += simd_shuffle_down(lo[qq][ii][2],  2);
                            lo[qq][ii][3] += simd_shuffle_down(lo[qq][ii][3],  2);
                        }

                        if (NE > 16) {
                            lo[qq][ii][0] += simd_shuffle_down(lo[qq][ii][0],  1);
                            lo[qq][ii][1] += simd_shuffle_down(lo[qq][ii][1],  1);
                            lo[qq][ii][2] += simd_shuffle_down(lo[qq][ii][2],  1);
                            lo[qq][ii][3] += simd_shuffle_down(lo[qq][ii][3],  1);
                        }
                    }
                }

                if ((DV4/NL % NW == 0) || ty == 0) {
                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                        FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                            so4[qq*DV4 + ii*NL] += lo[qq][ii];
                        }
                    }
                }
            }
        }

        if (FC_flash_attn_ext_vec_has_sinks && sgitg == 0 && iwg == 0) {
            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                const float m = M[qq];
                const float s = tiisg == 0 ? ((device const float *) sinks)[iq2] : -FLT_MAX/2;

                M[qq] = simd_max(max(M[qq], s));

                const float ms = exp(m - M[qq]);
                const float vs = exp(s - M[qq]);

                S[qq] = S[qq]*ms + simd_sum(vs);

                if ((DV4/NL % NW == 0) || ty == 0) {
                    FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                        so4[qq*DV4 + ii*NL] *= ms;
                    }
                }
            }
        }

        // these are needed for reducing the results from the simdgroups (reuse the ss buffer)
        if (tiisg == 0) {
            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                ss[2*qq + 0] = (s_t) S[qq];
                ss[2*qq + 1] = (s_t) M[qq];
            }
        }
    }

    so4 -= tiisg;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // parallel reduce
    for (short r = NSG/2; r > 0; r >>= 1) {
        if (sgitg < r) {
            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                const float S0 = ss[                2*qq + 0];
                const float S1 = ss[r*(SH/2) +      2*qq + 0];

                const float M0 = ss[                2*qq + 1];
                const float M1 = ss[r*(SH/2) +      2*qq + 1];

                const float Mx  = max(M0, M1);

                const float ms0 = exp(M0 - Mx);
                const float ms1 = exp(M1 - Mx);

                const float Sx  = S0*ms0 + S1*ms1;

                if (tiisg == 0) {
                    ss[2*qq + 0] = Sx;
                    ss[2*qq + 1] = Mx;
                }

                // O_0 = diag(ms0)*O_0 + diag(ms1)*O_1
                for (short i = tiisg; i < DV4; i += NW) {
                    so4[qq*DV4 + i] = so4[qq*DV4 + i]*ms0 + so4[qq*DV4 + i + r*Q*PV4]*ms1;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // final rescale with 1/S and store to global memory
    if (sgitg == 0) {
        const int64_t nrows = args.ne3*args.ne2*args.ne1;

        device float4 * dst4 = (device float4 *) dst;
        device float  * dst1 = (device float  *) dst + nrows*DV*NWG; // the S and M are stored after the results

        FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
            const int iq1_q = iq1*Q + qq;
            if (iq1_q >= args.ne01) {
                continue;
            }

            const int64_t rid = FC_flash_attn_ext_vec_gqa_fold
                ? (iq3*args.ne2*args.ne1 + iq2*args.ne01 + iq1_q)
                : (iq3*args.ne2*args.ne1 + iq2 + iq1_q*args.ne1);

            const float Sval = NWG == 1 ? (ss[2*qq + 0] == 0.0f ? 0.0f : 1.0f/ss[2*qq + 0]) : 1.0f;

            // interleave the workgroup data
            for (short i = tiisg; i < DV4; i += NW) {
                dst4[rid*DV4*NWG + NWG*i + iwg] = (float4) so4[qq*DV4 + i]*Sval;
            }

            // store S and M
            if (NWG > 1) {
                if (tiisg == 0) {
                    dst1[rid*(2*NWG) + 2*iwg + 0] = ss[2*qq + 0];
                    dst1[rid*(2*NWG) + 2*iwg + 1] = ss[2*qq + 1];
                }
            }
        }
    }

#undef NWG
#undef NSG
#undef NS10
#undef NS20
}
