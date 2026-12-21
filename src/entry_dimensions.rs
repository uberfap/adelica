use crate::{TensorError, TensorProduct};

/// An exact product of positive dimensions, without materializing a tensor.
///
/// The factors need not be prime. A product with no factors is one.
#[derive(Clone, Debug)]
pub struct DimensionProduct {
    factors: Vec<u32>,
}

impl DimensionProduct {
    /// Non-unit cardinalities in index insertion order.
    ///
    /// An ambient entry count repeats each index once per incident site;
    /// a nonzero entry count includes each index only once. The factors
    /// remain available even if [Self::checked_value] overflows.
    pub fn factors(&self) -> &[u32] {
        &self.factors
    }

    /// Converts the product to an integer, or returns `None` if it exceeds
    /// `u128::MAX`.
    pub fn checked_value(&self) -> Option<u128> {
        self.factors
            .iter()
            .try_fold(1u128, |value, &factor| value.checked_mul(factor.into()))
    }

    /// Estimates the base-two logarithm without forming the product.
    ///
    /// Available even when [Self::checked_value] overflows.
    pub fn log2(&self) -> f64 {
        log2_product(self.factors.iter().copied())
    }
}

fn log2_product(factors: impl Iterator<Item = u32>) -> f64 {
    factors.map(|factor| f64::from(factor).log2()).sum()
}

impl TensorProduct {
    /// Returns the dimension at one site, or [TensorError::UnknownSite]
    /// if the site ID is outside this product.
    ///
    /// The local basis records one independent label per incident index, so
    /// the dimension is the product of those cardinalities. An isolated site
    /// has dimension one. Coincident points still have separate site IDs.
    pub fn local_dimension(&self, site: usize) -> Result<DimensionProduct, TensorError> {
        if site >= self.site_count() {
            return Err(TensorError::UnknownSite(site));
        }
        let factors = self
            .supports()
            .filter_map(|(sites, values)| (values > 1 && sites.contains(&site)).then_some(values))
            .collect();
        Ok(DimensionProduct { factors })
    }

    /// Returns the local dimensions in site ID order.
    ///
    /// Computes all dimensions in one pass over the index supports. A
    /// product with no sites has no local dimensions.
    pub fn local_dimensions(&self) -> Vec<DimensionProduct> {
        let mut dimensions = vec![
            DimensionProduct {
                factors: Vec::new()
            };
            self.site_count()
        ];
        for (sites, values) in self.supports().filter(|&(_, values)| values > 1) {
            for &site in sites {
                dimensions[site].factors.push(values);
            }
        }
        dimensions
    }

    /// Counts all scalar entries in the ambient tensor format, including zeros.
    ///
    /// This is the product of the local dimensions, or equivalently the
    /// product of each index cardinality raised to the size of its support.
    /// The empty product is a scalar with one entry. This is not a rank or
    /// a count of nonzero entries.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor_geometry::{Point, TensorProduct};
    ///
    /// let points = [(0., 0.), (1., 0.), (2., 0.)]
    ///     .map(|(x, y)| Point::new(x, y).unwrap());
    /// let mut tensor = TensorProduct::new(points);
    /// tensor.add_index(&[0, 1], 2).unwrap();
    /// tensor.add_index(&[1, 2], 3).unwrap();
    ///
    /// assert_eq!(tensor.local_dimension(1).unwrap().checked_value(), Some(6));
    /// // The format is 2 × 6 × 3, even though only 6 entries are nonzero.
    /// assert_eq!(tensor.ambient_entry_count().checked_value(), Some(36));
    /// ```
    pub fn ambient_entry_count(&self) -> DimensionProduct {
        let factors = self
            .supports()
            .filter(|&(_, values)| values > 1)
            .flat_map(|(sites, values)| std::iter::repeat_n(values, sites.len()))
            .collect();
        DimensionProduct { factors }
    }

    /// Counts the nonzero scalar entries of this unweighted copy-index product.
    ///
    /// Each independent index supplies one label choice; the same label occurs
    /// at every site in the support. Because each support is nonempty, its
    /// label can be recovered from any incident site. Thus different global
    /// choices never collide, and every nonzero scalar entry equals one.
    ///
    /// This differs from [Self::ambient_entry_count], which also counts zeros
    /// by repeating each cardinality for every incident site. The empty
    /// product has one nonzero entry.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor_geometry::{Point, TensorProduct};
    ///
    /// let mut tensor = TensorProduct::new([Point::new(0., 0.).unwrap(); 2]);
    /// tensor.add_index(&[0, 1], 4).unwrap();
    /// assert_eq!(tensor.nonzero_entry_count().checked_value(), Some(4));
    /// assert_eq!(tensor.ambient_entry_count().checked_value(), Some(16));
    /// assert_eq!(tensor.frobenius_norm(), Some(2.));
    /// assert_eq!(tensor.log2_frobenius_norm(), 1.);
    /// ```
    pub fn nonzero_entry_count(&self) -> DimensionProduct {
        let factors = self.nonunit_cardinalities().collect();
        DimensionProduct { factors }
    }

    /// Estimates the base-two logarithm of the Frobenius norm.
    ///
    /// The sum of squared entries equals the exact nonzero entry count in
    /// this 0/1 model. The returned estimate is half the sum of the binary
    /// logarithms of the cardinalities. It does not allocate or require
    /// the count or norm to fit in an integer or a floating-point value.
    pub fn log2_frobenius_norm(&self) -> f64 {
        log2_product(self.nonunit_cardinalities()) / 2.
    }

    /// Estimates the Frobenius norm of this 0/1 tensor.
    ///
    /// Takes the square root of the nonzero entry count without forming an
    /// overflowing squared norm. Returns `None` if the floating-point
    /// estimate is not finite. [Self::log2_frobenius_norm] remains available.
    pub fn frobenius_norm(&self) -> Option<f64> {
        const SQUARE_SCALE: f64 = f64::from_bits(1535 << 52); // 2^512
        const NORM_SCALE: f64 = f64::from_bits(1279 << 52); // 2^256

        let mut square = 1.;
        let mut shifts = 0;
        for factor in self.nonunit_cardinalities() {
            // Before multiplication square < 2^512 and factor < 2^32.
            square *= f64::from(factor);
            if square >= SQUARE_SCALE {
                square /= SQUARE_SCALE;
                shifts += 1;
                if shifts == 4 {
                    // The norm is at least 2^1024.
                    return None;
                }
            }
        }

        let mut norm = square.sqrt();
        for _ in 0..shifts {
            norm *= NORM_SCALE;
        }
        norm.is_finite().then_some(norm)
    }

    fn nonunit_cardinalities(&self) -> impl Iterator<Item = u32> + '_ {
        self.supports()
            .filter_map(|(_, values)| (values > 1).then_some(values))
    }
}
