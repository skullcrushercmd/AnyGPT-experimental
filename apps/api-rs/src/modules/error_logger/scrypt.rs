//! scrypt (RFC 7914), byte-compatible with Node's `crypto.scryptSync(password, salt,
//! keylen)` defaults (N = 16384, r = 8, p = 1). Used for the provider-unique error
//! fingerprints so they match fingerprints written by the TypeScript service (shared
//! Redis set and `provider-unique-errors.jsonl`).

use sha2::Sha256;

pub const NODE_DEFAULT_N: usize = 16384;
pub const NODE_DEFAULT_R: usize = 8;
pub const NODE_DEFAULT_P: usize = 1;

#[inline(always)]
fn salsa20_8(b: &mut [u32; 16]) {
    let mut x = *b;
    for _ in 0..4 {
        macro_rules! qr {
            ($a:expr, $b:expr, $c:expr, $d:expr) => {
                x[$b] ^= x[$a].wrapping_add(x[$d]).rotate_left(7);
                x[$c] ^= x[$b].wrapping_add(x[$a]).rotate_left(9);
                x[$d] ^= x[$c].wrapping_add(x[$b]).rotate_left(13);
                x[$a] ^= x[$d].wrapping_add(x[$c]).rotate_left(18);
            };
        }
        // Column round.
        qr!(0, 4, 8, 12);
        qr!(5, 9, 13, 1);
        qr!(10, 14, 2, 6);
        qr!(15, 3, 7, 11);
        // Row round.
        qr!(0, 1, 2, 3);
        qr!(5, 6, 7, 4);
        qr!(10, 11, 8, 9);
        qr!(15, 12, 13, 14);
    }
    for i in 0..16 {
        b[i] = b[i].wrapping_add(x[i]);
    }
}

/// BlockMix_{Salsa20/8, r}: `input` and `output` hold 2r 64-byte blocks as u32 words.
fn block_mix(input: &[u32], output: &mut [u32], r: usize) {
    let mut x = [0u32; 16];
    x.copy_from_slice(&input[(2 * r - 1) * 16..2 * r * 16]);
    for i in 0..2 * r {
        for k in 0..16 {
            x[k] ^= input[i * 16 + k];
        }
        salsa20_8(&mut x);
        // Even blocks go to the first half, odd blocks to the second half.
        let dest = if i % 2 == 0 { (i / 2) * 16 } else { (r + i / 2) * 16 };
        output[dest..dest + 16].copy_from_slice(&x);
    }
}

fn ro_mix(block: &mut [u8], n: usize, r: usize) {
    let words = 32 * r;
    let mut x: Vec<u32> = block.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let mut y = vec![0u32; words];
    let mut v = vec![0u32; words * n];
    for i in 0..n {
        v[i * words..(i + 1) * words].copy_from_slice(&x);
        block_mix(&x, &mut y, r);
        std::mem::swap(&mut x, &mut y);
    }
    for _ in 0..n {
        let j = (x[(2 * r - 1) * 16] as usize) & (n - 1);
        for k in 0..words {
            x[k] ^= v[j * words + k];
        }
        block_mix(&x, &mut y, r);
        std::mem::swap(&mut x, &mut y);
    }
    for (chunk, w) in block.chunks_exact_mut(4).zip(x.iter()) {
        chunk.copy_from_slice(&w.to_le_bytes());
    }
}

/// scrypt(password, salt, N, r, p) -> `dk_len` bytes. `n` must be a power of two > 1.
pub fn scrypt(password: &[u8], salt: &[u8], n: usize, r: usize, p: usize, dk_len: usize) -> Vec<u8> {
    assert!(n > 1 && n.is_power_of_two(), "scrypt N must be a power of two");
    let block_len = 128 * r;
    let mut b = vec![0u8; p * block_len];
    pbkdf2::pbkdf2_hmac::<Sha256>(password, salt, 1, &mut b);
    for i in 0..p {
        ro_mix(&mut b[i * block_len..(i + 1) * block_len], n, r);
    }
    let mut out = vec![0u8; dk_len];
    pbkdf2::pbkdf2_hmac::<Sha256>(password, &b, 1, &mut out);
    out
}

/// `crypto.scryptSync(password, salt, keylen)` with Node's defaults.
pub fn scrypt_node_default(password: &[u8], salt: &[u8], dk_len: usize) -> Vec<u8> {
    scrypt(password, salt, NODE_DEFAULT_N, NODE_DEFAULT_R, NODE_DEFAULT_P, dk_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc7914_vector() {
        // RFC 7914 section 12, second vector (N=1024, r=8, p=16).
        let out = scrypt(b"password", b"NaCl", 1024, 8, 16, 64);
        assert_eq!(
            hex::encode(out),
            "fdbabe1c9d3472007856e7190d01e9fe7c6ad7cbc8237830e77376634b3731622eaf30d92e22a3886ff109279d9830dac727afb94a83ee6d8360cbdfa2cc0640"
        );
    }

    #[test]
    fn matches_node_scrypt_sync() {
        // node -e "console.log(require('crypto').scryptSync('hello','api:provider_unique_error_fingerprints',32).toString('hex'))"
        assert_eq!(
            hex::encode(scrypt_node_default(b"hello", b"api:provider_unique_error_fingerprints", 32)),
            include_str!("node_scrypt_vector.txt").trim()
        );
    }
}
