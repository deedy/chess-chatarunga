//! Bitboard utilities and plain Magic Bitboards for fast sliding-piece attack lookup.

use crate::types::{Color, Square};
use std::sync::OnceLock;

pub const FILE_A: u64 = 0x0101_0101_0101_0101;
pub const FILE_B: u64 = FILE_A << 1;
pub const FILE_G: u64 = FILE_A << 6;
pub const FILE_H: u64 = FILE_A << 7;
pub const NOT_FILE_A: u64 = !FILE_A;
pub const NOT_FILE_H: u64 = !FILE_H;
pub const NOT_FILE_AB: u64 = !(FILE_A | FILE_B);
pub const NOT_FILE_GH: u64 = !(FILE_G | FILE_H);

pub const RANK_1: u64 = 0x0000_0000_0000_00FF;
pub const RANK_2: u64 = RANK_1 << 8;
pub const RANK_3: u64 = RANK_1 << 16;
pub const RANK_4: u64 = RANK_1 << 24;
pub const RANK_5: u64 = RANK_1 << 32;
pub const RANK_6: u64 = RANK_1 << 40;
pub const RANK_7: u64 = RANK_1 << 48;
pub const RANK_8: u64 = RANK_1 << 56;
pub const LIGHT_SQUARES: u64 = 0x55AA_55AA_55AA_55AA;

#[inline(always)]
pub const fn bb(sq: Square) -> u64 {
    1u64 << sq
}

#[inline(always)]
pub fn pop_lsb(b: &mut u64) -> Square {
    let sq = b.trailing_zeros() as Square;
    *b &= *b - 1;
    sq
}

#[inline(always)]
pub const fn file_bb(file: u8) -> u64 {
    FILE_A << file
}

#[inline(always)]
pub const fn rank_bb(rank: u8) -> u64 {
    RANK_1 << (rank * 8)
}

#[derive(Clone, Copy)]
struct Magic {
    mask: u64,
    magic: u64,
    shift: u32,
    offset: usize,
}

pub struct Tables {
    pub knight: [u64; 64],
    pub king: [u64; 64],
    pub pawn_att: [[u64; 64]; 2],
    /// Squares strictly between sq1 and sq2 (exclusive of endpoints), 0 if not aligned.
    pub between: [[u64; 64]; 64],
    /// Full ray/line passing through both sq1 and sq2 (inclusive), 0 if not aligned.
    pub line: [[u64; 64]; 64],
    /// Adjacent files mask for each file 0..8.
    pub adj_files: [u64; 8],
    /// Passed pawn front span mask `[color][sq]`.
    pub passed_mask: [[u64; 64]; 2],
    rook_magics: [Magic; 64],
    bishop_magics: [Magic; 64],
    rook_table: Vec<u64>,
    bishop_table: Vec<u64>,
}

static TABLES: OnceLock<Tables> = OnceLock::new();

#[inline(always)]
pub fn tables() -> &'static Tables {
    TABLES.get_or_init(init_tables)
}

#[inline(always)]
pub fn knight_attacks(sq: Square) -> u64 {
    tables().knight[sq as usize]
}

#[inline(always)]
pub fn king_attacks(sq: Square) -> u64 {
    tables().king[sq as usize]
}

#[inline(always)]
pub fn pawn_attacks(color: Color, sq: Square) -> u64 {
    tables().pawn_att[color.idx()][sq as usize]
}

#[inline(always)]
pub fn bishop_attacks(sq: Square, occ: u64) -> u64 {
    let t = tables();
    let m = unsafe { *t.bishop_magics.get_unchecked(sq as usize) };
    let idx = (((occ & m.mask).wrapping_mul(m.magic)) >> m.shift) as usize;
    unsafe { *t.bishop_table.get_unchecked(m.offset + idx) }
}

#[inline(always)]
pub fn rook_attacks(sq: Square, occ: u64) -> u64 {
    let t = tables();
    let m = unsafe { *t.rook_magics.get_unchecked(sq as usize) };
    let idx = (((occ & m.mask).wrapping_mul(m.magic)) >> m.shift) as usize;
    unsafe { *t.rook_table.get_unchecked(m.offset + idx) }
}

#[inline(always)]
pub fn queen_attacks(sq: Square, occ: u64) -> u64 {
    bishop_attacks(sq, occ) | rook_attacks(sq, occ)
}

#[inline(always)]
pub fn between_bb(s1: Square, s2: Square) -> u64 {
    tables().between[s1 as usize][s2 as usize]
}

#[inline(always)]
pub fn line_bb(s1: Square, s2: Square) -> u64 {
    tables().line[s1 as usize][s2 as usize]
}

fn rook_mask(sq: usize) -> u64 {
    let r = sq / 8;
    let f = sq % 8;
    let mut m = 0u64;
    for rr in (r + 1)..7 {
        m |= 1u64 << (rr * 8 + f);
    }
    for rr in 1..r {
        m |= 1u64 << (rr * 8 + f);
    }
    for ff in (f + 1)..7 {
        m |= 1u64 << (r * 8 + ff);
    }
    for ff in 1..f {
        m |= 1u64 << (r * 8 + ff);
    }
    m
}

fn bishop_mask(sq: usize) -> u64 {
    let r = (sq / 8) as i32;
    let f = (sq % 8) as i32;
    let mut m = 0u64;
    for &(dr, df) in &[(1, 1), (1, -1), (-1, 1), (-1, -1)] {
        let mut rr = r + dr;
        let mut ff = f + df;
        while rr > 0 && rr < 7 && ff > 0 && ff < 7 {
            m |= 1u64 << (rr * 8 + ff);
            rr += dr;
            ff += df;
        }
    }
    m
}

fn rook_attacks_slow(sq: usize, occ: u64) -> u64 {
    let r = (sq / 8) as i32;
    let f = (sq % 8) as i32;
    let mut att = 0u64;
    for &(dr, df) in &[(1, 0), (-1, 0), (0, 1), (0, -1)] {
        let mut rr = r + dr;
        let mut ff = f + df;
        while (0..8).contains(&rr) && (0..8).contains(&ff) {
            let bit = 1u64 << (rr * 8 + ff);
            att |= bit;
            if occ & bit != 0 {
                break;
            }
            rr += dr;
            ff += df;
        }
    }
    att
}

fn bishop_attacks_slow(sq: usize, occ: u64) -> u64 {
    let r = (sq / 8) as i32;
    let f = (sq % 8) as i32;
    let mut att = 0u64;
    for &(dr, df) in &[(1, 1), (1, -1), (-1, 1), (-1, -1)] {
        let mut rr = r + dr;
        let mut ff = f + df;
        while (0..8).contains(&rr) && (0..8).contains(&ff) {
            let bit = 1u64 << (rr * 8 + ff);
            att |= bit;
            if occ & bit != 0 {
                break;
            }
            rr += dr;
            ff += df;
        }
    }
    att
}

// Multipliers from the original xorshift64* search (rook seed 0x123456789abcdef0,
// bishop seed 0xfedcba9876543210), indexed by square for the masks above.
#[rustfmt::skip]
const ROOK_MAGICS: [u64; 64] = [
    0x0180008028d34000, 0x2040002000100044, 0x0200208200400810, 0x7100080500201001,
    0x0a00200810020004, 0x8100080204000100, 0x3580008022000100, 0x008006450004a080,
    0x00c0800020400090, 0x9000401000402002, 0x0160801000200080, 0x0003001001002008,
    0x0000800400080080, 0x0000800400800200, 0x2141010002000401, 0x120500044600a900,
    0x0000208000804000, 0x0000808020004013, 0x00a0008020100080, 0x00b0004008004400,
    0x4006020008211084, 0x3000808004000200, 0x40a0040090084102, 0x0420020014806504,
    0x8000400580017080, 0x4040200080400080, 0x1400100480200480, 0x0005220200108940,
    0x0023000500080010, 0x800a008080020400, 0x0401002100020084, 0x1004210200144484,
    0x0800400028800082, 0x021a200641401001, 0x084280a003801000, 0x0200100101002008,
    0x9001000801001004, 0x1001002803000400, 0x0104100104000208, 0x8000008842001914,
    0x8000800040008020, 0x1a30144020004008, 0x0010002804002000, 0x1008001000808008,
    0x2029001008010004, 0x0002000409020010, 0x0090420108040010, 0x0058810080420004,
    0x0420402102008200, 0x0010004000200840, 0x8011408020120600, 0x7800480010008280,
    0x2248000c004200c0, 0x0002000811040200, 0x000008100a990400, 0x1000240900964200,
    0x8880470010208001, 0x0001001200802042, 0x4004200010084101, 0x0400200409001001,
    0x0622010490200802, 0x140100084204006d, 0x0028080090010204, 0x1022044100803402,
];

#[rustfmt::skip]
const BISHOP_MAGICS: [u64; 64] = [
    0x01080801082e0011, 0x0045010802138028, 0x4094841409400010, 0x0088208220054200,
    0x8482021004000820, 0x00010120102022c0, 0x2001011002200080, 0x0241044202204220,
    0x0004200821013420, 0x2000041004010423, 0x8200440812214004, 0x0000040408800112,
    0x0700820210800000, 0x0648409044200080, 0x081002280108092a, 0x0140002a08040400,
    0x0010008520080100, 0x80a0000408220058, 0x0930000208220522, 0x140800a082004202,
    0x0004010201210000, 0x980a000109100200, 0x4004000082080210, 0x00810108808801b0,
    0x00601010a3420202, 0x00aa218250040080, 0x280840444c040980, 0x2024004084010002,
    0x0491010009104010, 0x4010210142804104, 0x00080600010882c0, 0x4040410010888821,
    0x2088444000440900, 0x0001043029202950, 0xb024060201010c00, 0x8400042008240100,
    0x0004040400001100, 0x0460148b00102400, 0x0004008090222800, 0x0502048901202404,
    0x1086503008000440, 0x0400880802800900, 0x8200140201000800, 0x0c04a12214020802,
    0x0000201200840410, 0x8029060092000104, 0x0042042104004202, 0x0a101080a0800101,
    0x2002008484400340, 0x0410804118202900, 0x0008204244108040, 0x1028840820881001,
    0x0800016002048460, 0x0033110230010000, 0x4045184801040080, 0x1090508208404000,
    0x2262008088084200, 0x8003002108080480, 0x400020120100a200, 0x0000008080841100,
    0x0a02101044505400, 0x1040001011220820, 0x0000050450042100, 0x00400200890a0184,
];

fn build_magics(is_rook: bool) -> ([Magic; 64], Vec<u64>) {
    let mut magics = [Magic {
        mask: 0,
        magic: 0,
        shift: 0,
        offset: 0,
    }; 64];
    let mut table = Vec::with_capacity(if is_rook { 102400 } else { 5248 });
    let multipliers = if is_rook { &ROOK_MAGICS } else { &BISHOP_MAGICS };

    for (sq, &magic) in multipliers.iter().enumerate() {
        let mask = if is_rook {
            rook_mask(sq)
        } else {
            bishop_mask(sq)
        };
        let bits = mask.count_ones();
        let size = 1usize << bits;
        let shift = 64 - bits;

        let offset = table.len();
        table.resize(offset + size, 0);

        // Carry-Rippler enumeration of all subsets of mask.
        let mut sub = 0u64;
        loop {
            let idx = (sub.wrapping_mul(magic) >> shift) as usize;
            table[offset + idx] = if is_rook {
                rook_attacks_slow(sq, sub)
            } else {
                bishop_attacks_slow(sq, sub)
            };
            sub = sub.wrapping_sub(mask) & mask;
            if sub == 0 {
                break;
            }
        }

        magics[sq] = Magic {
            mask,
            magic,
            shift,
            offset,
        };
    }
    (magics, table)
}

fn init_tables() -> Tables {
    let mut knight = [0u64; 64];
    let mut king = [0u64; 64];
    let mut pawn_att = [[0u64; 64]; 2];
    for sq in 0..64 {
        let b = 1u64 << sq;
        knight[sq] = ((b << 17) & NOT_FILE_A)
            | ((b << 15) & NOT_FILE_H)
            | ((b << 10) & NOT_FILE_AB)
            | ((b << 6) & NOT_FILE_GH)
            | ((b >> 17) & NOT_FILE_H)
            | ((b >> 15) & NOT_FILE_A)
            | ((b >> 10) & NOT_FILE_GH)
            | ((b >> 6) & NOT_FILE_AB);
        let lr = ((b << 1) & NOT_FILE_A) | ((b >> 1) & NOT_FILE_H);
        let b_lr = b | lr;
        king[sq] = lr | (b_lr << 8) | (b_lr >> 8);
        pawn_att[0][sq] = ((b << 7) & NOT_FILE_H) | ((b << 9) & NOT_FILE_A);
        pawn_att[1][sq] = ((b >> 9) & NOT_FILE_H) | ((b >> 7) & NOT_FILE_A);
    }

    let (rook_magics, rook_table) = build_magics(true);
    let (bishop_magics, bishop_table) = build_magics(false);

    let mut between = [[0u64; 64]; 64];
    let mut line = [[0u64; 64]; 64];
    for s1 in 0..64 {
        let r1 = rook_attacks_slow(s1, 0);
        let b1 = bishop_attacks_slow(s1, 0);
        for s2 in 0..64 {
            if s1 == s2 {
                continue;
            }
            let b_s1 = 1u64 << s1;
            let b_s2 = 1u64 << s2;
            if r1 & b_s2 != 0 {
                line[s1][s2] = (r1 & rook_attacks_slow(s2, 0)) | b_s1 | b_s2;
                between[s1][s2] = rook_attacks_slow(s1, b_s2) & rook_attacks_slow(s2, b_s1);
            } else if b1 & b_s2 != 0 {
                line[s1][s2] = (b1 & bishop_attacks_slow(s2, 0)) | b_s1 | b_s2;
                between[s1][s2] = bishop_attacks_slow(s1, b_s2) & bishop_attacks_slow(s2, b_s1);
            }
        }
    }

    let mut adj_files = [0u64; 8];
    for f in 0..8 {
        if f > 0 {
            adj_files[f] |= file_bb((f - 1) as u8);
        }
        if f < 7 {
            adj_files[f] |= file_bb((f + 1) as u8);
        }
    }

    let mut passed_mask = [[0u64; 64]; 2];
    for sq in 0..64 {
        let f = sq % 8;
        let r = sq / 8;
        let files = file_bb(f as u8) | adj_files[f];
        let mut w_front = 0u64;
        for rr in (r + 1)..8 {
            w_front |= rank_bb(rr as u8);
        }
        let mut b_front = 0u64;
        for rr in 0..r {
            b_front |= rank_bb(rr as u8);
        }
        passed_mask[0][sq] = files & w_front;
        passed_mask[1][sq] = files & b_front;
    }

    Tables {
        knight,
        king,
        pawn_att,
        between,
        line,
        adj_files,
        passed_mask,
        rook_magics,
        bishop_magics,
        rook_table,
        bishop_table,
    }
}

#[test]
fn magic_attacks_match_slow_rays() {
    for sq in 0..64 {
        for rook in [true, false] {
            let slow = if rook { rook_attacks_slow } else { bishop_attacks_slow };
            let lookup = if rook { rook_attacks } else { bishop_attacks };
            // Include edge squares so the test doesn't depend on the magic masks.
            let rays = slow(sq, 0);
            let mut occ = rays;
            loop {
                assert_eq!(
                    lookup(sq as Square, occ),
                    slow(sq, occ),
                    "sq={sq} occ={occ:#x} rook={rook}"
                );
                if occ == 0 {
                    break;
                }
                occ = (occ - 1) & rays;
            }
        }
    }
}
